"""billiards_g1: billiards (billiards-3) with the cue in the hands of a Unitree G1 (docs/ARCHITECTURE.md §2, §4).

Everything below is billiards' except the stroke. Each shot the robot, teleported to a legal stance outside the table,
bends and strokes in MuJoCo (stage.py); where its cue tip meets the cue ball the cue's state is measured (pooltool's
V0, phi, theta, a, b) and pooltool plays the table from it (eightball.Game.shoot, through BilliardsMatch.execute).
The official task is the Engineer track's, open robot control (sport.toml [modes.low] official = "open"): the low
level, the stroke itself as one command per turn (StrokeLayer: the stance, the bridge, the robot's joint targets
through the robot library's arbiter and plan updates at given control steps; stroke_command). The high level (the shot
as in billiards plus the bridge, played by the platform's stroke skill: skill.py; ShootLayer) has no task; it serves
the platform's own players and checks.
The scripted opponent strokes with the platform's skill too and plans only strokes the robot can play
(eightball.REACH = skill.reachable). Both logs keep the command as sent: the skill is deterministic, so a replay
plans the same stroke again.

From billiards' docstring:

One rack of American 8-ball (WPA Rules of Play, 2025-09-15) on pooltool 0.6.0's event-based physics. Two formats on
one plugin. `eightball`: one seat (A) against the scripted opponent of eightball.py (levels 1-3, eightball_opponent.py); `duel`: seat A
(player 0) against seat B (player 1). In both formats the seed's coin toss decides who breaks (breaker()).

The simulator files are the legacy ones (eightball.py since billiards-3: the planning opponent of levels 1-3 and the coin toss, the
rack, the shot and the rules unchanged): eightball.py (rack, shot simulation, rules, the scripted
opponent, eightball.Match) and duel_core.py (duel_core.Duel = eightball.Game with two seats); the players' camera is
headcam.py (billiards_g1-3: the G1's head camera, drawn by MuJoCo; render.py, billiards' PIL renderer, now draws only
for spectators). The four groups of contract ②:
  world        BilliardsMatch wraps eightball.Match (eightball) or duel_core.Duel (duel); state_digest = their
               state_sha() (so the legacy golden recordings replay to the same hash)
  actions      low level only: {"type": "shoot", aim_deg, speed, spin_x, spin_y, [cue_x, cue_y], [call]}, checked
               against the schema and then by the rules (eightball.Game.check: ball in hand, the call) before it is
               logged; the chess clocks at the shot ride along (clock_left_s) for the tie rule at the shot limit
  referee      phase / scores (balls left in each player's group, 7 while the table is open) / tiebreaks / to_move;
               in `eightball` the scripted opponent plays inside apply(), right after the player's shot, until it is
               the player's turn again (the legacy service did that after the review)
  observation  observe (the score board, ball in hand, the call rule, the balls on the table by number, the shots
               since your last one; no coordinates) + the G1's head camera (billiards_g1-3): from where the robot
               stands, or from a look the observation query asks for ({"x", "y", "yaw"[, "q"][, "bridge"]}: the robot
               placed kinematically, at most MAX_LOOKS per seat and shot), drawn by the sport itself (camera_job ->
               worker_call: headcam.py), one PNG
The execution noise and the rack keep the legacy draws (numpy default_rng([seed, 7919, k]) and ([seed, 8])): moving
them to core.rng would change every shot and break the golden replays. The only other random number is the coin toss
for the break (breaker(): core.rng stream "coin_toss"; both formats since billiards-3).
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from collections import OrderedDict


def _writable_dirs() -> None:
    """pooltool writes its config under $HOME/.config/pooltool and caches its numba kernels next to its own files
    (compiled into the image at build time). A process that can write neither (a non-root user without a home, e.g.
    the checks' docker runs) fails at import: give it a home and a numba cache of its own under the temp directory
    (pooltool writes its default config there, numba compiles once). Never changes a result."""
    import importlib.util
    import tempfile
    tmp = tempfile.gettempdir()
    home = os.path.expanduser("~")
    if not os.access(home, os.W_OK):
        os.environ["HOME"] = os.path.join(tmp, f"home-{os.getuid()}")
        os.makedirs(os.environ["HOME"], exist_ok=True)
    spec = importlib.util.find_spec("pooltool")
    where = os.path.dirname(spec.origin) if spec and spec.origin else None
    if where and not os.access(where, os.W_OK) and not os.environ.get("NUMBA_CACHE_DIR"):
        os.environ["NUMBA_CACHE_DIR"] = os.path.join(tmp, f"numba-cache-{os.getuid()}")


_writable_dirs()

# PRACFIX 11-06: a full break and a slow single-ball shot compile every numba kernel a practice shot runs (cushion,
# ball-ball and pocket events; no result is kept)
WARM_SHOTS = ("import eightball as E; E.simulate(E.rack(1), 90.0, 7.0, 0.0, 0.0, continuous=True, head_check=True); "
              "E.simulate({'cue': (0.3, 0.3), '1': (0.5, 0.9)}, 80.0, 2.0, 0.1, -0.2, theta=5.0)")


def _warm_table() -> None:
    """PRACFIX 11-06: pooltool's numba kernels compile on a table's first shot (about 20-60 s on one core): the cache the
    image carries does not match every host CPU, and a non-root process caches under the temp directory
    (_writable_dirs). In the practice service's own process (python3 -m core.practice, PRACTICE_PORT set; never a
    world process, a check, a match or a replay) one background process plays WARM_SHOTS once at the service's
    start, so the cache is written before the seat's first practice world shoots (every later process of the
    container reads it). Never changes a result: the kernels are the same, compiled earlier."""
    import multiprocessing
    main = sys.modules.get("__main__")
    spec = getattr(main, "__spec__", None)
    if (not os.environ.get("PRACTICE_PORT") or multiprocessing.parent_process() is not None
            or getattr(spec, "name", None) != "core.practice" or any(a.startswith("--") for a in sys.argv[1:])):
        return
    import subprocess
    import threading
    try:
        p = subprocess.Popen([sys.executable, "-c", f"import sys; sys.path.insert(0, {HERE_DIR!r}); {WARM_SHOTS}"],
                             cwd=HERE_DIR, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        return
    threading.Thread(target=p.wait, daemon=True).start()     # reaped when it ends


HERE_DIR = os.path.dirname(os.path.abspath(__file__))
_warm_table()
import duel_core as D  # noqa: E402
import numpy as np  # noqa: E402
import eightball as E8  # noqa: E402
import headcam as HC  # noqa: E402  (the players' camera: the G1's head camera, drawn by MuJoCo)
import stage  # noqa: E402
import stroke_codec as Z  # noqa: E402  (the compact form of a stroke's columns: public, the seat's toolkit has it)
from core import parity  # noqa: E402  (core 0.4.7: the scripted opponent's timing and information)
from core import platform_seat  # noqa: E402  (our branch: the scripted opponent as a turn platform seat)
from core.rng import stream  # noqa: E402
from core.spec import load  # noqa: E402
from core.sport import FINISHED, PLAYING, MatchBase, MatchConfig, Phase, Refused, SchemaLayer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = load(HERE)                                   # sport.toml
PLUGIN = os.path.join(HERE, "plugin.py")
PLATFORM_REPLY_S = 900.0                # one decision of the scripted opponent in its platform seat (core/platform_seat.py
                                        # turn_seat; core's default 60 s is a real-time program's): its looks and detector
                                        # (levels 1 and 2) or up to 6 trial strokes (level 3) on one core; measured: see
                                        # the internal screening notes
E8.PERCEIVE = lambda pos: perceived(pos)             # levels 1 and 2 (peers) plan on the table their camera shows
E8.REACH = lambda *a: reachable(*a)                  # the scripted opponent plans only strokes the robot can play
REVISION = "billiards_g1-12"            # -12: three official levels (the unified level rule, 11-06): the former level 2 dropped, the former level 4 (privileged) is level 3, each program unchanged; -11: the scripted opponent split out of eightball.py into eightball_opponent.py (play unchanged), the practice sandbox in the seat (package 1, the table's Python), the cameras per turn, the practice service warms the table's numba kernels at its start (practice only; #780's -10a); -10: the chess clock 7200 s (60 shots x 120 s), the retest-only level thinks 60 s a turn; -9: the 120 s shot time (D22), a seat's cue speed limited only by the robot (D17: the table's clip 7 m/s), at most 20 void shots a player (D10), a CPU seat; -8: two-handed strokes (D21), the 60 s shot time (D22), no policies in the seat, the GPU training kit in the seat; -7: the head camera as the real G1's (headcam.MOUNT, 42.5 deg); -6: the hand bridge too in a player's stance (the rest keeps the walking stance); the break at 1.75 m/s with the cloth bridge; -5: the closed bridge on the cloth (bridge cloth: a player's stance, a pendulum stroke); -4: the cue hand a loose pivot once the cue lies in the bridge (D19), the rest's grips behind the balance point; -3: the players see only the G1's head camera (looks; the peers' four looks); -2: Engineer only (joints), peers + BOSS, the lean stance, no hands; -1 copied from billiards-3. v0.2 sport revision; billiards-1: FIRST_PLAYER broke in the duel (legacy:
                                        # eightball-turn-2, eightball-duel-turn-2); billiards-2: a seeded coin toss decides
                                        # (duel); billiards-3: the planning opponent (levels 1-3; its strokes checked
                                        # by the rules, a kick search when snookered), the toss in eightball too, the
                                        # sight camera at the cue ball's 5 cm cell, placements reported without where
OPP = "opponent"                        # the scripted opponent's side in the `eightball` format
import skill_api  # noqa: E402  (the skill API's contract: the shot's fields, the low level's skill)
FACTS = skill_api.FACTS                         # the platform's stroke skill's public facts (robot_facts.json: skill.py,
BRIDGES = skill_api.BRIDGES                     # its reach models and calibration are private, [package]; it is
E8.V_RANGE = skill_api.V_RANGE                  # imported only where the platform strokes: the high level, the opponent)
CALLS = skill_api.CALLS
SCHEMA = {"shoot": dict(skill_api.FIELDS)}      # the high level's act = the skill API's request (skill_api.py)
BRIDGE = SCHEMA["shoot"]["bridge"]
PLACE_AND_CALL = {k: SCHEMA["shoot"][k] for k in ("cue_x", "cue_y", "call")}
STROKE_S = 15.0                                 # the stroke's time (stage.run's cap_s): no contact by then is a foul
                                                # (15 s: room for a ~5 s step into a player's stance after the teleport)
MAX_STROKE_ROWS = int(STROKE_S * 100)           # a plan's rows (10 ms each) are at most the stroke's time
MAX_STROKE_BYTES = 60 * 1024                    # a stroke command's JSON (compact) at most: a request is at most 64 KiB
GRIP_RANGE = (0.1, round(stage.CUE_LEN - stage.TIP_R - 0.02, 4))   # m behind the dome centre: the hand on the cue
LOW_SCHEMA = {"stroke": {
    "stance": {"type": "vector", "len": 3, "unit": "m, m, deg",
               "doc": "where the robot stands: its pelvis x, y on the floor (the table's frame) and its facing (deg, "
                      "counter-clockwise from +x), each rounded to 6 decimals (the toolkit's stage.run rounds the "
                      "same); outside the table (/spec robot.stance); the platform teleports the robot there in its "
                      "carry posture (the feet side by side) before the stroke; a staggered stance is the robot's own "
                      "step, in its rows"},
    "bridge": BRIDGE,
    "rows": {"type": "matrix", "unit": "rad",
             "doc": f"the robot's joint targets, one row of {stage.NJ} (/spec robot.joints order) per 10 ms control "
                    f"step from the carry posture, at most {MAX_STROKE_ROWS} rows (sent to the robot library's joint "
                    f"arbiter as plans of at most {stage.MAX_ROWS}; its range, speed and continuity checks: a refused "
                    "plan ends the stroke); a plan that ends holds its last row. The whole command is at most "
                    f"{MAX_STROKE_BYTES} bytes of JSON (a request is at most 64 KiB): send a long stroke's columns in "
                    "the compact form (rows_z, qd_z, tau_z, kp_z, kd_z)"},
    "qd": {"type": "matrix", "default": None, "unit": "rad/s", "doc": "optional joint speed targets, the rows' shape"},
    "tau": {"type": "matrix", "default": None, "unit": "N m",
            "doc": "optional joint torque feed-forward, the rows' shape (within the peak torques)"},
    "kp": {"type": "matrix", "default": None,
           "doc": f"optional joint stiffness: {stage.NJ} values, or one row of them per row (capped, /spec)"},
    "kd": {"type": "matrix", "default": None,
           "doc": f"optional joint damping: {stage.NJ} values, or one row of them per row (capped, /spec)"},
    **{f"{c}_z": {"type": "list", "default": None,
                  "doc": f"{c} in the compact form instead (/opt/robot/stroke_codec.py encode({c}, SCALES['{c}']): a "
                         f"list of base64 strings; the values on a grid of {Z.SCALES[c]:g}, integers coded along time): "
                         "what a whole stroke needs to fit a request"} for c in ("rows", "qd", "tau", "kp", "kd")},
    "grip_m": {"type": "number", "min": GRIP_RANGE[0], "max": GRIP_RANGE[1], "default": None, "unit": "m",
               "doc": "where the right hand holds the cue, behind the tip's dome centre (default /spec robot.cue "
                      "grip_m of the bridge); the carry posture is the same, the cue slides in the hand"},
    "ext_m": {"type": "number", "default": 0.0, "unit": "m",
              "doc": f"the cue's add-on extender, one of {list(stage.EXTENDERS)}"},
    "updates": {"type": "list", "default": None,
                "doc": "optional plan updates [{k, rows[, qd, tau, kp, kd]}] at rising control steps k (1 <= k, at "
                       "or before the end of the plan in force): from step k the plan is the update's rows (the plan "
                       "in force then ends with them and holds its last row, until the next update); a column the "
                       "update leaves out keeps the plan in force's own values; k + its rows <= "
                       f"{MAX_STROKE_ROWS}. An update supersedes the plan from its k on, so each part needs its rows "
                       "only up to the next update's k. Decided before the stroke (one command per turn: no "
                       "callback during it); the robot's own rehearsal in the toolkit's stage (stage.run's controller) "
                       "gives the same stroke"},
    **PLACE_AND_CALL}}
TILES = [{"camera": "head", "x": 0, "y": 0, "width": HC.SIZE[0], "height": HC.SIZE[1]}]
MAX_LOOKS = 12                                  # looks (observations with a look query) per seat and shot
LOOK_KEYS = ("x", "y", "yaw", "q", "bridge")
BALL_IN_HAND = {None: None, "kitchen": "above the head string (y < L/4)", "anywhere": "anywhere"}
PRACTICE_SEED0 = 1_000_000                      # a practice world's seed: 1 000 000 + S (core/practice.py)
PRACTICE_OPPONENTS = ("none", "practice_player", "self")   # public content only (decided 10-21): never a scripted level
PP_MODES = ("strong", "l1")             # the practice player's modes (/new scene {"practice_player": MODE}), the first
                                        # the default (C3 11-02): strong reads its own seat's true table (truth_state)
RETEST_LEVELS = {21: "strong"}          # format eightball's retest-only opponent level -> the practice player's mode (sport.toml
                                        # [devworld.practice_player] platform_levels; framework/growth's strongest tier): never
                                        # offered to a seat (not in [formats.eightball] levels, the official ladder, the seeds,
                                        # the instruction or /spec); PPOpponent
PP_THINK_S = (20, 600)                  # s: /new scene {"think_s": T}, the practice player's thinking a turn at most (its
                                        # default: pp_player.MODES wall, 60 s; more is slower and stronger)
_VIEWS: OrderedDict = OrderedDict()     # drawn observations (state, look) -> PNG, a small cache


def reachable(cue, phi: float, balls: dict) -> bool:
    """skill.reachable: a stroke some bridge plays (the platform's skill, private: imported only here)."""
    import skill
    return skill.reachable(cue, phi, balls)


def perceived(pos: dict) -> dict:
    """The table a peer opponent (levels 1 and 2) sees: its own four looks with the players' head camera (the detector's
    LOOKS: standing in the carry posture at the middle of each side and each end, facing the table's centre), the
    platform's detector on each image (builtin_players.detector(): the reference's perceive.py) and its fusion (each
    ball from the look where it is nearest and not occluded). A ball no look shows is left out of the table it plans
    on; a cue ball no look shows (none in the detector's measurement) is taken at the head spot, so the stroke it
    plans misses."""
    import builtin_players as bp
    P = bp.detector()
    P.set_table(table_spec())
    views = [P.detect(*HC.look(pos, (v["x"], v["y"], v["yaw"]))) for v in P.LOOKS.values()]
    seen = P.fuse(views, [k for k in pos if k != "cue"])
    out = {k: (float(v[0]), float(v[1])) for k, v in seen["balls"].items()}
    if "cue" in pos:
        cue = seen["cue"] if seen["cue"] is not None else E8.HEAD_SPOT
        out["cue"] = (float(cue[0]), float(cue[1]))
    return out


def table_spec() -> dict:
    """/spec table: the playing surface, the balls, the pockets, the spots and the heights (the robot's frame)."""
    return {"frame": "the robot's (robot.frame): x, y on the playing surface, z up from the floor",
            "playing_surface": {"x": [0.0, round(E8.W, 4)], "y": [0.0, round(E8.L, 4)]},
            "ball_radius": E8.R, "cloth_z": stage.CLOTH_Z, "ball_centre_z": round(stage.BALL_Z, 6),
            "cushion_m": HC.CUSHION, "rail_m": stage.RAIL_W, "rail_top_z": round(stage.RAIL_TOP, 4),
            "pockets": {k: {"centre_xy": [round(float(c[0]), 4), round(float(c[1]), 4)],
                            "radius": float(E8.TABLE.pockets[k].radius), "where": E8.POCKET_NAMES[k]}
                        for k, c in E8.POCKETS.items()},
            "head_spot": [round(E8.HEAD_SPOT[0], 4), round(E8.HEAD_SPOT[1], 4)],
            "foot_spot": [round(E8.FOOT_SPOT[0], 4), round(E8.FOOT_SPOT[1], 4)],
            "head_string_y": round(E8.HEAD_STRING_Y, 4)}


SIDES_AB = ("A", "B")


def seat_side(cfg) -> str:
    """Format eightball (SEATVAR 11-11): the duel side the seat plays, run parameter `seat_side` (RO_PARAMS {"seat_side":
    "A" | "B"}): A (the default, as before: player 0 of the duel) or B (player 1, as seat B of the duel); the scripted
    opponent is the other player. The two players of a rack differ in nothing a player observes: the same robot, the
    same start (headcam.HOME) and table frame, the rack drawn from the seed, the execution scatter drawn per shot number
    (eightball.scatter), every text relative (you / opponent). So the world keeps the seat as its player 0 and the
    scripted opponent as player 1 (their roles: the opponent's planner and draws are keyed by its role), and the side
    is recorded only (final.json seat_side). Who breaks is the run parameter `first` (match_first)."""
    v = str((cfg.params or {}).get("seat_side") or "A").strip().upper()
    if v not in SIDES_AB:
        raise ValueError(f"seat_side must be A or B, not {v!r}")
    return v


def match_first(cfg, me: str) -> bool:
    """Format eightball (SEATVAR 11-11): run parameter `first` (RO_PARAMS {"first": "A" | "B"}), the side named for the
    coin toss of the break, the duel's meaning of FIRST_PLAYER ([formats.duel] first, breaker: the named side breaks when
    the toss falls 0, the other side when it falls 1); none: the seat's own side, as before. Returns whether the seat's
    side is the named one."""
    v = (cfg.params or {}).get("first")
    if v in (None, ""):
        return True
    v = str(v).strip().upper()
    if v not in SIDES_AB:
        raise ValueError(f"first must be A or B, not {v!r}")
    return v == me


def breaker(cfg, seat_named: bool = True) -> str:
    """The side that breaks (duel: a seat; eightball: the player's seat or OPP). A coin toss drawn from the seed decides it (core.rng stream "coin_toss"; deviation
    D9: replaces the lag of WPA 1.2 / 4.1, whose winner chooses who breaks): FIRST_PLAYER (cfg.first) breaks when it
    falls 0, the other seat when it falls 1. The toss depends on the seed only, so the two first orders of a seed are
    still the same rack mirrored (each seat breaks once), and over seeds the side named first breaks half the time:
    the break is worth about 6 pp of win rate between the reference players, which the legacy rule (FIRST_PLAYER
    always breaks) put entirely on the first side. Same rule as curling's hammer toss. eightball (billiards-3): the same
    toss, the player breaks when it falls 0 and the scripted opponent when it falls 1 (billiards-2: level 1 the player,
    level 2 the opponent, so the break's edge was part of the difference between the levels)."""
    toss = int(stream(cfg, "coin_toss").integers(2))
    if len(cfg.side_list()) == 1:
        if not seat_named:                   # SEATVAR (11-11): run parameter `first` names the opponent's side
            return OPP if toss == 0 else cfg.seats[0]
        return cfg.seats[0] if toss == 0 else OPP
    first = cfg.first if cfg.first in cfg.seats else cfg.seats[0]
    return first if toss == 0 else D.OTHER[first]


def caller_query():
    """The observation query of the current /observe call. WORKAROUND for a missing core hook: the core passes the
    query to Match.cameras(seat, query) but calls Match.camera_job(seat) (a sport that draws its own images) without
    it, so this reads the `query` local of the calling core frame (core.service.Service.camera_job or
    core.local.Views.view). Remove once the core passes the query to camera_job."""
    f = sys._getframe(2)
    for _ in range(6):
        if f is None:
            break
        if f.f_globals.get("__name__", "").startswith("core.") and "query" in f.f_locals:
            q = f.f_locals["query"]
            return q if isinstance(q, dict) else None
        f = f.f_back
    return None


def look_of(query) -> dict | None:
    """A look query {"x", "y", "yaw"[, "q"][, "bridge"]} read (raises Refused): the pelvis's floor point and facing
    (degrees counter-clockwise from +x) of a stance where a stroke may stand (the carry posture 1 cm clear of the
    table, stage.legal_stance), the robot's 29 joint angles q within their ranges (optional: the body posed, its feet
    where the carry posture has them), the bridge it holds (optional). None for no look ({} or None)."""
    if not query:
        return None
    if not isinstance(query, dict) or set(query) - set(LOOK_KEYS):
        raise Refused(f"an observation query is a look {{x, y, yaw[, q][, bridge]}} (/spec cameras); unknown fields: "
                      f"{sorted(set(query) - set(LOOK_KEYS)) if isinstance(query, dict) else query}")
    look = {k: _floats(k, query.get(k), ()) for k in ("x", "y", "yaw")}
    look["yaw"] = round(look["yaw"] % 360.0, 6)
    look["bridge"] = query.get("bridge", "rest")
    if look["bridge"] not in BRIDGES:
        raise Refused(f"bridge must be one of {list(BRIDGES)}")
    if query.get("q") is not None:
        q = np.array(_floats("q", query["q"], (stage.NJ,)))
        A = stage.world(look["bridge"]).arb
        bad = np.flatnonzero((q < A.lo - 1e-9) | (q > A.hi + 1e-9))
        if len(bad):
            j = int(bad[0])
            raise Refused(f"q: {stage.JOINTS[j]} = {q[j]:.4f} outside its range [{A.lo[j]:.4f}, {A.hi[j]:.4f}]")
        look["q"] = [float(v) for v in q]
    why = stage.legal_stance((look["x"], look["y"], math.radians(look["yaw"])), look["bridge"])
    if why:
        raise Refused(f"the robot cannot stand there: {why} (a look stands where a stroke may: on the floor outside "
                      "the table, /spec robot.stance)")
    return look


def pp_truth(g) -> dict:
    """The practice player's own truth (sport.toml [devworld.practice_player] truth_state; mode strong, its own seat
    only): every ball's true position and its own coming shot's scatter at contact (eightball.scatter, shot g.k)."""
    dphi, dv, da, db = E8.scatter(g.seed, g.k)
    return {"balls": {k: [round(float(v[0]), 6), round(float(v[1]), 6)] for k, v in sorted(g.pos.items())},
            "scatter": {"phi_deg": round(dphi, 6), "speed_rel": round(dv, 6), "a": round(da, 6), "b": round(db, 6)}}


def pp_view(g, p: int, mode: str) -> dict:
    """The practice player's view of player p's turn in a match (a retest-only level, PPOpponent): the state fields it
    reads in a practice world (Billiards.observe of its seat) and, mode strong, its own truth (pp_truth)."""
    st = {"shot_number": g.k + 1, "balls_on_table": g.objects_left(), "cue_ball_on_table": "cue" in g.pos,
          "your_group": g.group_name(p), "opponent_group": g.group_name(1 - p)}
    if not g.done and g.turn == p:
        st.update(break_shot=not g.break_done, ball_in_hand=BALL_IN_HAND[g.ball_in_hand], on_the_8=g.on_the_8(p),
                  call_required=g.must_call(p))
    if g.done:
        st["result"] = g.result
    st["practice_player"] = {"mode": mode, **({"truth": pp_truth(g)} if mode == "strong" else {})}
    return {"state": st}


class PlatformStrokes:
    """The platform's strokes (skill.py, private) for the high level and the scripted opponent: planned, played,
    checked (playable) and, for level 3, rehearsed (corrected). The match (BilliardsMatch) and the opponent's
    platform seat program (OpponentProgram) each keep their own caches: deterministic, a cache never changes a
    result."""

    def __init__(self):
        self._plans: OrderedDict = OrderedDict()             # (table, request) -> the skill's stroke (never state)
        self._strokes: OrderedDict = OrderedDict()           # (table, request) -> level 3's measured stroke

    def planned(self, pos: dict, dec: dict, bridge: str) -> dict:
        """The platform skill's stroke for a shot from this table (skill.plan; raises skill.Infeasible). Cached: the
        high level's parse checks it and apply plays it; deterministic, so the cache never changes a result."""
        key = (tuple(sorted((k, round(v[0], 9), round(v[1], 9)) for k, v in pos.items())), bridge,
               round(dec["aim_deg"], 9), round(dec["speed"], 9), round(dec.get("spin_x", 0.0), 9),
               round(dec.get("spin_y", 0.0), 9))
        if key not in self._plans:
            import skill                                     # the platform's stroke skill (private: [package])
            self._plans[key] = skill.plan(pos, dec["aim_deg"], dec["speed"], dec.get("spin_x", 0.0),
                                          dec.get("spin_y", 0.0), bridge)
            while len(self._plans) > 8:
                self._plans.popitem(last=False)
        return self._plans[key]

    def platform_execute(self, p: int, pos: dict, dec: dict) -> dict:
        """The platform skill's stroke for a shot (BilliardsMatch.execute: the high level and the scripted opponent;
        the opponent's platform seat program: its own trials and checks)."""
        key = None
        if "rehearse" in dec:                                # level 3: its trials (eightball_opponent.trial_value) and its shot
            key = (tuple(sorted((k, round(v[0], 9), round(v[1], 9)) for k, v in pos.items())), dec.get("bridge"),
                   *(round(float(dec.get(f, 0.0)), 9) for f in ("aim_deg", "speed", "spin_x", "spin_y")))
            if key in self._strokes:                         # are one deterministic stroke: made once
                return dict(self._strokes[key])
        seen = dec.get("view") or pos                        # a peer opponent strokes at the table it perceives
        plan, bridge, d, why = self.platform_plan(seen, dec)
        if plan is None:
            st = {"contact": False, "bridge": bridge, "infeasible": why}
        else:
            if dec.get("rehearse"):                          # level 3: its stroke rehearsed on the true table first,
                plan = self.corrected(pos, d, bridge, plan)  # the measured miss taken off the request
            st = dict(platform_stroke(pos, bridge, plan), bridge=bridge, stance=plan["stance"])
        if key is not None:
            self._strokes[key] = st
            while len(self._strokes) > 16:
                self._strokes.popitem(last=False)
        return dict(st)

    def platform_plan(self, seen: dict, dec: dict):
        """The platform skill's stroke for a shot on the table `seen`: (plan, bridge, the request planned, None) or
        (None, bridge, None, why it cannot). The decision's bridge, else the first that plans it (the scripted
        opponent's: the speed within what each stroke allows)."""
        import skill                                         # the platform's stroke skill (private: [package])
        bridges = [dec["bridge"]] if dec.get("bridge") else list(skill.BRIDGES)
        why = None
        for b in bridges:
            d = dec if dec.get("bridge") else dict(dec, speed=min(dec["speed"],
                                                                  skill.max_speed(seen, dec["aim_deg"], b)))
            try:
                return self.planned(seen, d, b), b, d, None
            except skill.Infeasible as exc:
                why = why or str(exc)
        return None, bridges[0], None, why

    def playable(self, p: int, seen: dict, dec: dict) -> str | None:
        """eightball.Match.playable (billiards_g1-3): why the platform cannot stroke the scripted opponent's decision
        on the table it sees (None: it can). Plans it as execute will (cached: the stroke is planned once)."""
        return self.platform_plan(seen, dec)[3]

    def corrected(self, pos: dict, d: dict, bridge: str, plan: dict) -> dict:
        """Level 3's privilege: a dry run of the platform's stroke (a fresh plan, so the real one's controller is
        untouched) measures the cue at contact; the request is moved by the miss (aim, speed, tip offset) and planned
        again; the original plan when the dry run makes no contact or the corrected one is infeasible."""
        import skill
        a, b = d.get("spin_x", 0.0), d.get("spin_y", 0.0)
        st = platform_stroke(pos, bridge, skill.plan(pos, d["aim_deg"], d["speed"], a, b, bridge))
        if not st.get("contact"):
            return plan
        miss = (st["phi"] - d["aim_deg"] + 180.0) % 360.0 - 180.0
        a2, b2 = 2 * a - st["a"], 2 * b - st["b"]
        r = math.hypot(a2, b2)
        if r > 0.45:
            a2, b2 = a2 * 0.45 / r, b2 * 0.45 / r
        d2 = dict(d, aim_deg=(d["aim_deg"] - miss) % 360.0, spin_x=a2, spin_y=b2,
                  speed=min(d["speed"] ** 2 / max(st["V0"], 1e-3), skill.max_speed(pos, d["aim_deg"], bridge)))
        try:
            return self.planned(pos, d2, bridge)
        except skill.Infeasible:
            return plan


def opponent_levels() -> dict:
    """The scripted opponent's levels (eightball_opponent.LEVELS: private, sport.toml [package] private_official),
    imported only where a match with a level needs them (never in the practice sandbox)."""
    import eightball_opponent                       # noqa: PLC0415
    return eightball_opponent.LEVELS


class SeatMatch(E8.Match):
    """eightball.Match whose scripted opponent decides in its platform seat (STANDARDS A2 rule 1; core/platform_seat.py
    TurnSeat, our branch: question 53 assumed answered yes). On its turn the world sends the program the game
    (a copy without its stroke hook), the level, the seed and level 3's reading of your strokes, and waits: the
    program (OpponentProgram, its own process and CPUs) decides on its copy as turn_decision does here (its looks and
    detector for levels 1 and 2, its trial strokes for level 3), so the match is the one the in-process opponent plays.
    seat None (a match without cfg.platform_seat, e.g. a recording made before; a copy of a match: a TurnSeat copies
    as None): it decides here."""

    seat = None
    pp = None                                       # a retest-only level's opponent in this process (PPOpponent)

    def turn_decision(self) -> dict:
        if self.seat is None and self.level in RETEST_LEVELS:
            self.pp = self.pp or PPOpponent(self.level, self.seed)
            return self.pp.decide(self.g)
        if self.seat is None:
            return super().turn_decision()
        g = copy.copy(self.g)
        g.execute = None
        return self.seat.decide({"game": g, "level": self.level, "seed": self.seed, "read": self.read})["decision"]


class OpponentProgram(PlatformStrokes):
    """The scripted opponent's program in its platform seat's process (Billiards.platform_program): decide(job) ->
    {"decision"}: eightball.Match.turn_decision on the job's game, with this program's own platform strokes (its
    checks for levels 1 and 2, its trials for level 3); at a retest-only level the practice player (PPOpponent, one for the
    match: it keeps what it learns from turn to turn, as in a practice world)."""

    pp = None

    def decide(self, job: dict) -> dict:
        g = job["game"]
        if int(job["level"]) in RETEST_LEVELS:
            self.pp = self.pp or PPOpponent(int(job["level"]), int(job["seed"]))
            return {"decision": self.pp.decide(g)}
        g.execute = self.execute
        m = E8.Match.__new__(E8.Match)
        m.level, m.seed, m.g, m.read = int(job["level"]), int(job["seed"]), g, job["read"]
        m.playable = self.playable
        return {"decision": m.turn_decision()}

    def execute(self, p: int, pos: dict, dec: dict) -> dict:
        return self.platform_execute(p, pos, dec)


class PPOpponent:
    """A retest-only level's opponent (RETEST_LEVELS; sport.toml [devworld.practice_player] platform_levels): the
    practice player (practice_player/ pp_player.Player, in the simulator directory only when the levels are declared:
    tools/sportlib.py) plays player 1's turns as it plays its seat in a practice world with opponent practice_player:
    its view (pp_view: its state and, mode strong, its own true table and its coming shot's scatter), its whole
    stroke of joint rows checked as a low-level seat's (stroke_command: the shapes and the arbiter's checks; the rules
    of the moment, eightball.Game.check). A stroke the checks refuse is asked again on the same table (the player bans
    a stroke that did not play from it), at most RETRIES times; then the match fails (the player's bug, never a result).
    It thinks up to THINK_S a turn, as in the matches (billiards_g1-10, the user 11-05: 60 s, pp_player.MODES strong
    wall, the practice world's default; the scene think_s option up to 600 s stays a practice choice), so its strokes
    depend on the machine: retest only."""

    RETRIES = 3
    THINK_S = 60.0                     # s a turn at most (billiards_g1-10; -9: PP_THINK_S[1], 600 s)

    def __init__(self, level: int, seed: int):
        d = os.path.join(HERE, "practice_player")
        if d not in sys.path:
            sys.path.insert(0, d)
        import pp_player                                 # noqa: PLC0415  (the practice player's own code)
        self.mode = RETEST_LEVELS[int(level)]
        self.player = pp_player.Player({}, OPP, int(seed))

    def decide(self, g) -> dict:
        why = None
        for _ in range(self.RETRIES):
            view = pp_view(g, 1, self.mode)
            view["state"]["practice_player"]["think_s"] = self.THINK_S
            body = self.player.act(view)
            try:
                dec = BilliardsMatch.decision(stroke_command(body))
                why = g.check(1, dec)
            except Refused as exc:
                why = str(exc)
            if not why:
                return dec
        raise RuntimeError(f"the practice player's stroke was refused {self.RETRIES} times: {why}")


class BilliardsMatch(MatchBase, PlatformStrokes):
    def __init__(self, cfg):
        self.cfg, self.k = cfg, 0                            # k: the players' shots (commands) so far
        self.clock_at_shot = {}                              # D22: each seat's chess clock left at its last shot
        self.link = None                                     # the scripted opponent's parity link (eightball)
        self.single = len(cfg.side_list()) == 1
        self.practice = dict((cfg.params or {}).get("practice") or {})   # a practice world (Billiards.practice_config)
        self.side, self.seat_named = "A", True               # SEATVAR (11-11): eightball with a level only (below)
        if (self.practice or not self.single) and any((cfg.params or {}).get(k) not in (None, "", "A", "a")
                                                      for k in ("seat_side", "first")):
            raise ValueError("seat_side / first B: format eightball with an opponent level only")
        if self.single and self.practice.get("opponent") == "none":     # practice: no opponent, its turns pass
            self.g = E8.Game(int(cfg.seed), 0)
            self.g.execute = self.execute
            self.mt, self.player = None, {cfg.seats[0]: 0}
            self.sides = [cfg.side_of(cfg.seats[0]), OPP]
        elif self.single:
            level = int(cfg.level or 1)
            if level not in opponent_levels() and level not in RETEST_LEVELS:
                raise ValueError(f"opponent level must be one of {sorted(opponent_levels())}")
            self.side = seat_side(cfg)                       # SEATVAR (11-11): recorded only (seat_side)
            self.seat_named = match_first(cfg, self.side)    # the side named for the break's coin toss
            g = E8.Game(int(cfg.seed), 0 if breaker(cfg, self.seat_named) != OPP else 1)
            g.execute = self.execute
            self.mt = SeatMatch.__new__(SeatMatch)           # eightball.Match with the guarded game
            self.mt.seat = self.pseat = platform_seat.turn_seat(PLUGIN, cfg, OPP, SPORT, PLATFORM_REPLY_S)
                                                             # its platform seat (a TurnSeat: its own process) when
                                                             # the match has one (cfg.platform_seat), else None
            self.mt.level, self.mt.seed, self.mt.g = level, int(cfg.seed), g
            self.mt.read = [] if opponent_levels().get(level, {}).get("privileged") else None   # level 3 reads your strokes (Match.shot)
            self.mt.opening = None                           # follow() below, once execute is wired
            self.mt.playable = self.playable                 # a peer re-decides a stroke the platform refuses
            self.link = parity.PlatformLink(parity.seat_timing(cfg, DECL), OPP)
            if level in RETEST_LEVELS:
                self.link.model("truth", "the practice player's own view: the true table and its coming shot's scatter")
            elif self.mt.read is not None:
                self.link.model("truth", "the true table, its trial strokes and your strokes as measured")
            else:
                self.link.model("camera", "four fixed looks a turn with the players' head camera, read by the "
                                          "platform's ball detector (a player: at most 12 looks a shot)")
            self.g = g
            self.player = {cfg.seats[0]: 0}
            self.sides = [cfg.side_of(cfg.seats[0]), OPP]
        else:
            self.d = D.Duel(int(cfg.seed), self.practice.get("breaks") or breaker(cfg))
            self.g = self.d.g
            self.g.execute = self.execute
            self.player = {"A": 0, "B": 1}
            self.sides = ["A", "B"]
        self.looks: dict = {}                                # seat -> (shot number, looks made at it)
        self._plans: OrderedDict = OrderedDict()             # (table, request) -> the skill's stroke (never state)
        self._strokes: OrderedDict = OrderedDict()           # (table, request) -> level 3's measured stroke
        if self.single and self.mt is not None:
            self.mt.opening = self.mt.follow()               # the opponent breaks (and runs while it pots) if the toss says so
            self.platform_played(self.mt.opening)

    # ---------------------------------------------------------------- world
    def state_digest(self):
        return self.g.state_sha()

    def schema(self, seat):
        return SCHEMA

    @staticmethod
    def decision(cmd) -> dict:
        """The decision dict of eightball.Game.shoot: a shot (high level: the skill strokes) or a stroke (low level:
        the player's own joint targets, under "plan")."""
        if cmd["type"] == "stroke":
            plan = plan_of(cmd)
            x, y, facing = cmd["stance"]
            plan["stance"] = [x, y, math.radians(facing)]          # the stage's yaw (rad)
            dec = {"type": "stroke", "bridge": cmd["bridge"], "plan": plan}
        else:
            dec = {"type": "shoot", "aim_deg": cmd["aim_deg"], "speed": cmd["speed"],
                   "spin_x": cmd.get("spin_x", 0.0), "spin_y": cmd.get("spin_y", 0.0), "bridge": cmd["bridge"]}
        if cmd.get("cue_x") is not None:
            dec["cue_xy"] = [cmd["cue_x"], cmd["cue_y"]]
        if cmd.get("call") is not None:
            dec["call"] = cmd["call"]
        return dec

    def execute(self, p: int, pos: dict, dec: dict) -> dict:
        """eightball.Game.execute: the robot's stroke in MuJoCo (stage.run) -> the cue at contact. Low level: the
        player's stance and joint targets with its plan updates (run_stroke); high level and the scripted opponent: the
        platform's skill (the opponent takes the first bridge that reaches, in skill.BRIDGES' order: the cloth, the
        hand, the rest; a stroke none can play fouls on the shot clock)."""
        if dec["type"] == "stroke":
            bridge, plan = dec["bridge"], dec["plan"]
            st = run_stroke(pos, bridge, plan, Loop(plan, updates=plan.get("updates") or ()))
            return dict(st, bridge=bridge, stance=plan["stance"])
        return self.platform_execute(p, pos, dec)

    def apply(self, seat, cmd):
        g = self.g
        if g.done or self.to_move() != seat:
            raise Refused("it is not your turn", 409)
        dec = self.decision(cmd)
        err = g.check(self.player[seat], dec)
        if err:
            raise Refused(err, 409 if err == "it is not your turn" else 400)
        used = self.shot_time(seat, cmd)
        if used is not None and used > E8.SHOT_CLOCK_S:     # D22: a shot later than the shot clock is a foul
            dec["late_s"] = round(used, 1)
        if self.single and self.mt is None:                  # practice, no opponent: its turns pass
            rec, opp = g.shoot(0, dec), []
            if not g.done and g.turn == 1:
                g.turn = 0                                   # (with ball in hand after your foul, as it would have)
                opp = [{"pass": "no opponent in this practice world: its turn passes"}]
        elif self.single:
            rec = self.mt.shot(dec)
            self.settle_tie(cmd.get("clock_left_s"))
            opp = self.mt.follow()                           # the scripted opponent, up to the player's next shot
            self.platform_played(opp)
        else:
            rec = self.d.play(seat, dec)
            opp = []
        self.settle_tie(cmd.get("clock_left_s"))
        self.k += 1
        return {"rec": rec, "opp": opp}

    def shot_time(self, seat, cmd) -> float | None:
        """D22: the seconds of the seat's own chess clock this shot took: since its previous shot was played (its
        review of that shot included: the clock runs only on its own turn), or since the match began. None without the
        clocks; in a local match (core.local) the clocks stand still, so no shot is late."""
        now = (cmd.get("clock_left_s") or {}).get(seat)
        if now is None:
            return None
        prev = self.clock_at_shot.get(seat, float(os.environ.get("CLOCK_S", "3600")))
        self.clock_at_shot[seat] = float(now)
        return prev - float(now)

    def platform_played(self, recs: list) -> None:
        """core 0.4.7 (core/parity.py): each stroke of the scripted opponent is decided and played on its turn, on the
        table of that moment, as a player's (the turn protocol): levels 1 and 2 through the state and the players'
        head camera, level 3 on the truth (sport.toml [[asymmetry]]). Report only: nothing in the match reads it."""
        ch = "truth" if self.mt.read is not None else "camera"
        for r in recs:
            k = int(r["k"])
            self.link.submit(k, [k], {"state": k, ch: k})
            self.link.due(k)

    def platform_turn_seats(self):
        """core/platform_seat.py TurnSeats: the scripted opponent's platform seat, when it has one."""
        seat = getattr(self, "pseat", None)
        return {OPP: seat} if seat is not None else {}

    def platform_report(self):
        """core 0.4.7: the scripted opponent's measured timing (core/parity.py PlatformLink)."""
        return {OPP: self.link.report()} if self.link is not None else {}

    def settle_tie(self, clocks):
        """A tie at the shot limit goes to the player with more chess-clock time left (the legacy services' rule,
        recorded in the state like there). eightball: the scripted opponent's clock never runs, so a tie goes to it;
        duel: equal clocks -> the player who did not break."""
        g = self.g
        if not g.done or g.winner is not None:
            return
        clocks = clocks or {}
        if self.single:
            mine = round(float(clocks.get(self.cfg.seats[0], 0.0)), 3)
            budget = float(os.environ.get("CLOCK_S", "3600"))
            g.resolve_tiebreak(0 if mine > budget else 1, [mine, budget])
        else:
            c = {s: round(float(clocks.get(s, 0.0)), 3) for s in D.SIDES}
            w = "A" if c["A"] > c["B"] else "B" if c["B"] > c["A"] else D.OTHER[self.d.first]
            self.d.resolve_tie(w, c)

    # ---------------------------------------------------------------- referee
    def to_move(self):
        if self.g.done:
            return None
        if self.single:
            return self.cfg.seats[0] if self.g.turn == 0 else None
        return self.d.turn

    def phase(self):
        return Phase(FINISHED, reason="match_over") if self.g.done else Phase(PLAYING)

    def balls_left(self, p: int) -> int:
        return len(self.g.left_in_group(p)) if self.g.group[p] else 7

    def ball_share(self, p: int) -> float:
        """The continuous score: p's share of the rack's progress, (p's group balls down + 1 if p won) / (the same for
        both players); 0.5 while nothing counts (both groups untouched, no winner). A ball counts for the group it
        belongs to, whoever pots it (WPA 4.5); an open table counts 0 for both."""
        g = self.g

        def done(q):
            return (7 - self.balls_left(q)) + (1 if g.done and g.winner == q else 0)
        a, b = done(p), done(1 - p)
        return round(a / (a + b), 4) if a + b else 0.5

    def continuous_score(self):
        """sport.toml [score] (from = "hook"): ball_share of each side, larger is better. The scores are the balls LEFT
        in each group (lower is better), so core's "share" of the scores would invert it."""
        return {self.sides[0]: self.ball_share(0), self.sides[1]: self.ball_share(1)}

    def scores(self):
        """The balls left in each side's group (an open table counts 7): LOWER IS BETTER (0 = cleared). Not points:
        the rack is decided by the 8 (tiebreaks), and the continuous score is ball_share (continuous_score)."""
        return {self.sides[0]: self.balls_left(0), self.sides[1]: self.balls_left(1)}

    def tiebreaks(self):
        sides = self.sides

        def rack(m):                                         # the rack decided by its rules (the 8, a foul on it)
            g = m.g
            if g.done and g.winner is not None and not str(g.result).startswith("shot limit"):
                return sides[g.winner]
            return None

        def balls(m):                                        # the shot limit: fewer balls left in the own group
            a, b = m.balls_left(0), m.balls_left(1)
            return None if a == b else (sides[0] if a < b else sides[1])

        def clock(m):
            tb = getattr(m.g, "tiebreak", None)
            if not tb or tb["clock_left_s"][0] == tb["clock_left_s"][1]:
                return None
            return sides[tb["winner"]]

        last = (lambda m: OPP) if self.single else (lambda m: D.OTHER[m.d.first])
        return [("rack", rack), ("balls_left", balls), ("chess_clock", clock), ("did_not_break", last)]

    # ---------------------------------------------------------------- observation
    def who(self, p, seat):
        return "you" if p == self.player[seat] else "opponent"

    def shot_text(self, s: dict, seat: str) -> dict:
        """What a player at the table knows about a shot (the legacy shot texts): who, the break, the first ball hit,
        the balls potted and their pockets, the foul, the call and whether it was made, the groups, the cue placement."""
        o = {"shot": s["k"] + 1, "player": self.who(s["player"], seat), "break": s["break"],
             "first_hit": s["first_hit"], "potted": s["potted"], "pockets": s["pockets"], "foul": s["foul"],
             "cue_ball_pocketed": s["cue_ball_pocketed"], "keeps_turn": s["keeps_turn"]}
        if s["call"]:
            o["call"], o["call_made"] = s["call"], s["call_made"]
        if s.get("void"):
            o["void"] = ("the physics engine could not resolve this shot: it is void (nothing moved, no foul) and the "
                         "same player shoots again")
        if s["cue_placed_at"]:                    # whether, not where (E3: the placement is a ball's coordinates)
            o["cue_placed"] = True
        if s["eight_respotted"]:
            o["eight_respotted"] = "the 8 was potted on the break and spotted again on the foot spot"
        if s["group_assigned"]:
            g = s["group_assigned"]
            o["groups_assigned"] = {self.who(s["player"], seat): g,
                                    self.who(1 - s["player"], seat): E8.OTHER_GROUP[g]}
        if s["game_over"]:
            o["game_over"] = s["result"]
        if s["player"] == self.player[seat]:
            o["your_shot"] = s["requested"]
            if s.get("stroke"):                   # the robot's own measurement of its cue at contact (or the foul)
                o["your_stroke"] = s["stroke"]
        return o

    def observe(self, seat, query=None):
        g, p = self.g, self.player[seat]
        mine = [i for i, s in enumerate(g.shots) if s["player"] == p]
        since = g.shots[mine[-1]:] if mine else g.shots
        out = {"shot_number": g.k + 1, "balls_on_table": g.objects_left(), "cue_ball_on_table": "cue" in g.pos,
               "breaker": self.who(g.breaker, seat), "your_group": g.group_name(p),
               "opponent_group": g.group_name(1 - p), "your_balls_left": self.balls_left(p),
               "opponent_balls_left": self.balls_left(1 - p), "your_shots": g.n_shots[p],
               "opponent_shots": g.n_shots[1 - p], "max_shots": E8.MAX_SHOTS,
               "shots_since_your_last": [self.shot_text(s, seat) for s in since]}
        if not g.done and g.turn == p:
            out.update(break_shot=not g.break_done, ball_in_hand=BALL_IN_HAND[g.ball_in_hand],
                       on_the_8=g.on_the_8(p), call_required=g.must_call(p))
        if g.done:
            out["result"] = g.result
        pr = self.practice
        if pr.get("opponent") == "practice_player" and seat != pr.get("seat"):     # the practice player's own seat
            mode = pr.get("mode") or PP_MODES[0]                                    # (never yours): its mode and,
            out["practice_player"] = {"mode": mode, **({"truth": pp_truth(g)} if mode == "strong" else {}),
                                      **({"think_s": pr["think_s"]} if pr.get("think_s") is not None else {})}
        return out

    def stand(self, seat) -> dict:
        """Where the seat's robot stands now: upright at its last stroke's stance facing the table's centre, holding
        that stroke's bridge; before its first stroke at the middle of the head end (headcam.HOME) with the rest."""
        p = self.player[seat]
        st = next((s["stroke"] for s in reversed(self.g.shots) if s["player"] == p and (s.get("stroke") or {}).get(
            "stance") is not None), None)
        if st is None:
            return {"x": HC.HOME[0], "y": HC.HOME[1], "yaw": HC.HOME[2], "bridge": "rest"}
        x, y = round(float(st["stance"][0]), 6), round(float(st["stance"][1]), 6)
        return {"x": x, "y": y, "yaw": round(HC.facing_centre(x, y), 6), "bridge": st.get("bridge") or "rest"}

    def camera_job(self, seat, query=None):
        """The observation's image: the seat's head camera, from a look (the query; counted, at most MAX_LOOKS per
        seat and shot: the next is refused) or from where its robot stands now. A look changes nothing in the match
        (the count is not its state: state_digest is the game's)."""
        if query is None:
            query = caller_query()
        look = look_of(query)
        k, n = self.looks.get(seat, (self.g.k, 0))
        n = n if k == self.g.k else 0
        if look is None:
            look = self.stand(seat)
        elif n >= MAX_LOOKS:
            raise Refused(f"at most {MAX_LOOKS} looks per shot: yours are used up until the next shot (an observation "
                          "without a query still shows the view from where your robot stands)")
        else:
            n += 1
            self.looks[seat] = (self.g.k, n)
        return view_job(dict(self.g.pos), look, self.g.state_sha(), MAX_LOOKS - n)

    def broadcast_frame(self):
        g = self.g
        return {"q": [], "balls": {k: [round(v[0], 5), round(v[1], 5)] for k, v in sorted(g.pos.items())},
                "score": self.scores(), "shot": g.k}

    def final_fields(self):
        """The legacy final.json fields the Season-1 readers use (live_board, regrade_transient, the graders)."""
        g = self.g
        out = {"result": g.result, "game_over": g.done, "tiebreak": getattr(g, "tiebreak", None),
               "shots": g.shots, "decisions": g.decisions, "n_shots_total": g.k, "eight_on_table": "8" in g.pos,
               "breaker": self.sides[g.breaker]}
        if self.single:
            ours = [s for s in g.shots if s["player"] == 0]
            out.update(level=self.mt.level if self.mt is not None else None, ball_share=self.ball_share(0), your_group=g.group[0], opponent_group=g.group[1],
                       your_balls_left=self.balls_left(0), opponent_balls_left=self.balls_left(1),
                       our_shots=sum(1 for s in ours if not s.get("void")),
                       opponent_shots=sum(1 for s in g.shots if s["player"] != 0 and not s.get("void")),
                       our_pots=sum(len(s["potted"]) for s in ours if not s["foul"]),
                       our_fouls=sum(1 for s in ours if s["foul"]))
        else:
            out.update(first_player=self.cfg.first, n_shots=g.k,
                       balls_left={s: self.d.balls_left(s) for s in D.SIDES},
                       ball_share={s: self.ball_share(i) for i, s in enumerate(D.SIDES)})
        if self.single and any(k in (self.cfg.params or {}) for k in ("seat_side", "first")):   # SEATVAR runs only
            out.update(seat_side=self.side, first_named=self.side if self.seat_named else
                       {"A": "B", "B": "A"}[self.side])
        out["physics_retries"] = sum(1 for s in g.shots if s.get("physics_retry"))
        out["physics_voids"] = sum(1 for s in g.shots if s.get("void"))
        return out


def view_job(pos: dict, look: dict, key, left: int | None = None) -> tuple[dict, dict]:
    """The camera job of a table seen from a look (Billiards.worker_call draws it: headcam.look) and its meta (the
    head camera's pose and intrinsics, the look, the looks left), as an observation has them."""
    stance, q = (look["x"], look["y"], look["yaw"]), look.get("q")
    cam = HC.camera(stance, look["bridge"], q)
    meta = {"cameras": [cam], "tiles": TILES,
            "look": {**{k: look[k] for k in ("x", "y", "yaw", "bridge")}, "posed": q is not None}}
    if left is not None:
        meta["looks_left"] = left
    return ({"pos": pos, "look": look, "key": (key, stance, look["bridge"], None if q is None else tuple(q))}, meta)


def rules_check(match, seat, cmd) -> None:
    """The rules of the moment (eightball.Game.check) for the seat on turn (a request out of turn is refused by
    apply, 409)."""
    if match.to_move() == seat:
        err = match.g.check(match.player[seat], match.decision(cmd))
        if err:
            raise Refused(err)


def place_and_call(body: dict) -> None:
    """Normalize the optional fields shared by both levels: the call (lower case, stripped), absent fields dropped."""
    if isinstance(body.get("call"), str):
        body["call"] = body["call"].strip().lower() or None
    for k in ("cue_x", "cue_y", "call"):
        if k in body and body[k] is None:
            del body[k]


class ShootLayer(SchemaLayer):
    """The high level: the shot as the schema says, normalized (aim modulo 360, the optional fields dropped when
    absent), checked by the rules of the moment (eightball.Game.check) and by the platform's stroke skill (a stroke
    the robot cannot play with that bridge from any legal stance is refused: skill.Infeasible), plus the chess clocks
    at the shot (ctx) for the tie rule at the shot limit."""
    level = "high"

    def __init__(self):
        super().__init__(ctx_keys=("clock_left_s",))

    def parse(self, seat, body, match, ctx):
        if isinstance(body, dict):
            body = dict(body)
            body.setdefault("type", "shoot")
            place_and_call(body)
        cmd = super().parse(seat, body, match, ctx)
        cmd["aim_deg"] = cmd["aim_deg"] % 360.0
        if math.hypot(cmd["spin_x"], cmd["spin_y"]) > E8.SPIN_MAX:
            raise Refused(f"tip offset too far from centre: sqrt(spin_x^2 + spin_y^2) must be <= {E8.SPIN_MAX} "
                          "(a miscue)")
        if (cmd["cue_x"] is None) != (cmd["cue_y"] is None):
            raise Refused("cue_x and cue_y go together (ball in hand: where to place the cue ball)")
        for k in ("cue_x", "cue_y", "call"):
            if cmd[k] is None:
                del cmd[k]
        rules_check(match, seat, cmd)
        if match.to_move() == seat:
            self.check_stroke(cmd, match)
        return cmd

    def check_stroke(self, cmd, match) -> None:
        """The platform's stroke skill can play the shot with its bridge (else Refused)."""
        import skill                                         # the platform's stroke skill (private: [package])
        dec = match.decision(cmd)
        try:
            match.planned(match.g.table_for(dec), dec, cmd["bridge"])
        except skill.Infeasible as exc:
            raise Refused(f"the robot cannot play this stroke with the {cmd['bridge']} bridge: {exc}")

    def reply(self, seat, cmd, info, match):
        out = {"accepted": {k: (f"{len(v)} rows" if isinstance(v, list) and v and isinstance(v[0], (list, dict))
                                else "compact" if k.endswith("_z") else v) for k, v in cmd.items()
                            if k != "clock_left_s"},
               "your_shot": match.shot_text(info["rec"], seat)}
        if match.single:
            # a pass (practice without an opponent: its turn passes) is told as it is
            out["opponent_shots"] = [r if "pass" in r else match.shot_text(r, seat) for r in info["opp"]]
        return out


class StrokeLayer(ShootLayer):
    """The low level: the stroke itself (stroke_command: LOW_SCHEMA). The stance (checked: on the floor outside the
    table, the carry posture touching nothing), the bridge, the joint targets from the carry posture (the robot
    library's arbiter checks: the joint ranges, the speed limits, the first row from the carry posture, gains finite and non-negative;
    stage.check_plan), the grip and the extender, the plan updates, and the shot's placement and call as at the high
    level (the rules of the moment). The open robot control of the Engineer track: one command per turn is the whole
    stroke, decided before it (no callback during it). Whatever the rows do is played: where the cue tip meets the
    cue ball, the cue's state goes to pooltool; a ball touched first or no contact in time is a foul
    (eightball.stroke_fault)."""
    level = "low"

    def schema(self, match, seat):
        return LOW_SCHEMA

    def parse(self, seat, body, match, ctx):
        size = len(json.dumps(body, separators=(",", ":"))) if isinstance(body, dict) else 0
        if size > MAX_STROKE_BYTES:
            raise Refused(f"the stroke is {size} bytes of JSON, at most {MAX_STROKE_BYTES} (a request is at most 64 KiB): "
                          "send its columns in the compact form (rows_z, qd_z, tau_z, kp_z, kd_z: "
                          "/opt/robot/stroke_codec.py encode), a gain that does not change as one row, and rows only "
                          "up to the tip's contact (a plan that ends holds its last row)")
        cmd = stroke_command(body)
        cmd["clock_left_s"] = ctx.get("clock_left_s")
        rules_check(match, seat, cmd)
        return cmd


PLAN_KEYS = ("rows", "qd", "tau", "kp", "kd", "grip_m", "ext_m", "updates")   # a stroke command's plan (decision)
UPDATE_KEYS = ("rows", "qd", "tau", "kp", "kd")                               # a plan update's


def stroke_command(body) -> dict:
    """A low-level stroke command (LOW_SCHEMA) read without the match (raises Refused): the shapes, finite numbers
    rounded to 6 digits, the grip and the extender, the recorded updates, the placement and the call as given; the
    arbiter's checks of the rows from the carry posture and the stance (stage.check_plan)."""
    if not isinstance(body, dict) or body.get("type", "stroke") != "stroke":
        raise Refused('the action must be a JSON object {"type": "stroke", ...} (game spec: the low level)')
    body = dict(body)
    place_and_call(body)
    extra = sorted(set(body) - set(LOW_SCHEMA["stroke"]) - {"type", "clock_left_s"})
    if extra:
        raise Refused(f"unknown fields: {extra}")
    cmd = {"type": "stroke", "bridge": body.get("bridge", "hand")}
    if cmd["bridge"] not in BRIDGES:
        raise Refused(f"bridge must be one of {list(BRIDGES)}")
    cmd["stance"] = _floats("stance", body.get("stance"), (3,))
    arr = columns(body, cmd)
    if body.get("grip_m") is not None:
        cmd["grip_m"] = _floats("grip_m", body["grip_m"], ())
        if not GRIP_RANGE[0] <= cmd["grip_m"] <= GRIP_RANGE[1]:
            raise Refused(f"grip_m must be in {list(GRIP_RANGE)} (m behind the tip's dome centre)")
    if body.get("ext_m") not in (None, 0, 0.0):
        cmd["ext_m"] = _floats("ext_m", body["ext_m"], ())
        if cmd["ext_m"] not in stage.EXTENDERS:
            raise Refused(f"ext_m must be one of {list(stage.EXTENDERS)}")
    if body.get("updates") is not None:
        cmd["updates"] = updates_of(body["updates"], len(arr["rows"]))
    for k in ("cue_x", "cue_y"):
        if k in body:
            cmd[k] = _floats(k, body[k], ())
    if (cmd.get("cue_x") is None) != (cmd.get("cue_y") is None):
        raise Refused("cue_x and cue_y go together (ball in hand: where to place the cue ball)")
    if "call" in body:
        if body["call"] not in CALLS:
            raise Refused("call must be BALL:POCKET (e.g. 3:rc) or safety")
        cmd["call"] = body["call"]
    err = stage.check_plan(cmd["bridge"], stance_rad(cmd["stance"]), arr["rows"], arr.get("qd"), arr.get("kp"),
                           arr.get("kd"), tau=arr.get("tau"), grip_m=cmd.get("grip_m"), ext_m=cmd.get("ext_m", 0.0))
    if err:
        raise Refused(err)
    return cmd


def columns(body: dict, cmd: dict) -> dict:
    """A stroke command's columns into cmd (raises Refused): each plain (plan_update: rounded to 6 digits) or compact
    (c_z: stroke_codec, kept as sent); rows or rows_z, the others optional. Returns them as the stage takes them (the
    compact ones decoded)."""
    both = sorted(c for c in UPDATE_KEYS if body.get(c) is not None and body.get(c + "_z") is not None)
    if both:
        raise Refused(f"give each column once: {both[0]} or {both[0]}_z")
    arr = {}
    for c in UPDATE_KEYS:
        if body.get(c + "_z") is not None:
            try:
                arr[c] = Z.decode(body[c + "_z"], Z.SCALES[c], m=stage.NJ)
            except ValueError as e:
                raise Refused(f"{c}_z: {e} (the compact form: /opt/robot/stroke_codec.py encode)") from None
            cmd[c + "_z"] = list(body[c + "_z"])
    plain = {c: body.get(c) for c in UPDATE_KEYS if c not in arr}
    if "rows" not in arr:
        arr["rows"] = cmd["rows"] = _floats("rows", plain.get("rows"), (None, stage.NJ), max_rows=MAX_STROKE_ROWS)
    n = len(arr["rows"])
    for c in ("qd", "tau", "kp", "kd"):
        v = plain.get(c)
        if c in arr:
            if len(arr[c]) != n:
                raise Refused(f"{c}_z has {len(arr[c])} rows, rows {n}")
        elif v is not None:
            flat = c in ("kp", "kd") and isinstance(v, list) and bool(v) and not isinstance(v[0], list)
            arr[c] = cmd[c] = _floats(c, v, (stage.NJ,) if flat else (n, stage.NJ))
    return arr


def plan_of(cmd: dict) -> dict:
    """A stroke command's plan as the stage takes it: the columns (the compact ones decoded), the grip, the extender,
    the updates."""
    plan = {k: cmd[k] for k in PLAN_KEYS if cmd.get(k) is not None}
    for c in UPDATE_KEYS:
        if cmd.get(c + "_z") is not None:
            plan[c] = Z.decode(cmd[c + "_z"], Z.SCALES[c]).tolist()
    return plan


def plan_update(body, max_rows: int) -> dict:
    """The arbiter's terms of a plan (raises Refused): rows (one per 10 ms control step, at most max_rows), qd and tau
    one row per row, kp and kd one row for all rows or one per row; finite numbers rounded to 6 digits."""
    if not isinstance(body, dict):
        raise Refused("a plan is an object {rows[, qd, tau, kp, kd]}")
    out = {"rows": _floats("rows", body.get("rows"), (None, stage.NJ), max_rows=max_rows)}
    n = len(out["rows"])
    for k in ("qd", "tau", "kp", "kd"):
        v = body.get(k)
        if v is not None:
            flat = k in ("kp", "kd") and isinstance(v, list) and bool(v) and not isinstance(v[0], list)
            out[k] = _floats(k, v, (stage.NJ,) if flat else (n, stage.NJ))
    return out


def updates_of(raw, n: int) -> list:
    """A stroke command's plan updates (raises Refused): [{k, rows[, qd, tau, kp, kd]}] (plan_update's terms) at rising
    control steps k >= 1, each at or before the end of the plan in force (n rows: the command's, then k + an update's
    rows; a plan that ends holds its last row until then), k + its rows <= MAX_STROKE_ROWS."""
    if not isinstance(raw, list) or len(raw) > MAX_STROKE_ROWS:
        raise Refused(f"updates must be a list of at most {MAX_STROKE_ROWS} plan updates")
    out, last = [], 0
    for u in raw:
        k = u.get("k") if isinstance(u, dict) else None
        if not _int(k) or not last < k <= n:
            raise Refused(f"each update needs a control step k with {last} < k <= {n} (after the last update, at or "
                          "before the end of the plan in force)")
        if set(u) - {"k", *UPDATE_KEYS}:
            raise Refused(f"an update holds k and {list(UPDATE_KEYS)}")
        p = plan_update(u, MAX_STROKE_ROWS - k)
        out.append({"k": k, **p})
        last, n = k, k + len(p["rows"])
    return out


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def stance_rad(stance) -> list:
    """A command's stance (x, y, facing deg) as the stage takes it (x, y, yaw rad)."""
    return [stance[0], stance[1], math.radians(stance[2])]


class Loop:
    """stage.run's controller of a low-level stroke: the plan updates at their control steps, either the command's own
    (`updates`: a stroke as sent, and as a replay plays it) or a skill's step() answers (`step`, every `every` control
    steps: the post-match diagnostic, lowlevel/evaluator.py; an answer that is no plan update, or one past the plan's
    end, is kept in `bad` and changes nothing). An update gives the plan from its step on; a column it leaves out keeps
    the plan in force's own values. The plan in force is tracked as stage.run tracks it, and every column it has is
    given to stage.run explicitly (so stage.run's own rule for a column left out never applies)."""
    period = 1

    def __init__(self, plan: dict, updates=(), step=None, every: int = skill_api.STEP_EVERY):
        n = len(plan["rows"])

        def full(v, default=None):
            v = default if v is None else v
            return None if v is None else np.array(np.broadcast_to(np.asarray(v, float), (n, stage.NJ)))
        kp, kd = stage.READY_GAINS                    # stage.run's gains of a plan without its own
        self.force = {"rows": full(plan["rows"]), "qd": full(plan.get("qd")), "tau": full(plan.get("tau")),
                      "kp": full(plan.get("kp"), kp), "kd": full(plan.get("kd"), kd)}
        self.at = {int(u["k"]): u for u in updates}
        self.live, self.every, self.bad = step, int(every), []

    def step(self, sensors):
        k = int(sensors["step"])
        if self.live is None:
            u = self.at.get(k)
        else:
            if k % self.every:
                return None
            ret = self.live(sensors)
            if ret is None:
                return None
            try:
                if k > len(self.force["rows"]):
                    raise Refused("the plan has ended: an update comes at or before its end")
                u = plan_update(ret, MAX_STROKE_ROWS - k)
            except Refused as exc:
                self.bad.append(f"step {k}: {exc}")
                return None
        return None if u is None else self.apply(k, u)

    def apply(self, k: int, u: dict) -> dict:
        """The plan from step k on (every column in force, explicit), now the plan in force."""
        n, out = len(u["rows"]), {}
        for c in UPDATE_KEYS:
            f = self.force[c]
            if u.get(c) is not None:
                val = np.broadcast_to(np.asarray(u[c], float), (n, stage.NJ))
            elif f is None:
                continue
            else:
                val = f[np.minimum(np.arange(k, k + n), len(f) - 1)]
            self.force[c] = np.vstack([f[:k] if f is not None else np.zeros((k, stage.NJ)), val])
            out[c] = val
        return out


def run_stroke(pos: dict, bridge: str, plan: dict, loop: Loop) -> dict:
    """stage.run of a low-level stroke's plan (decision(): the stance in rad) with its closed loop."""
    return stage.run(pos, bridge, plan["stance"], plan["rows"], qd=plan.get("qd"), kp=plan.get("kp"),
                     kd=plan.get("kd"), cap_s=STROKE_S, tau=plan.get("tau"), grip_m=plan.get("grip_m"),
                     ext_m=plan.get("ext_m", 0.0), controller=loop, rounded=False)   # (decision() rounded the stance)


def _floats(name, v, shape, max_rows=None, digits=6):
    """A finite number, vector or matrix of the given shape (None: any length >= 1), rounded to `digits` digits."""
    if not shape:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise Refused(f"{name} must be a finite number")
        return round(float(v), digits)
    if not isinstance(v, list) or (shape[0] is not None and len(v) != shape[0]) or not v:
        raise Refused(f"{name} must be a list of {shape[0] or 'one or more'} " + ("rows" if len(shape) > 1 else "numbers"))
    if max_rows is not None and len(v) > max_rows:
        raise Refused(f"{name}: at most {max_rows} rows")
    return [_floats(f"{name}[{i}]", x, shape[1:], digits=digits) for i, x in enumerate(v)]


def robot_spec() -> dict:
    """/spec robot: what a player needs to know of the robot, its tools and its limits (both levels)."""
    return {
        "body": "Unitree G1 (the robot library's bodies/unitree_g1: 29 DOF, 1.32 m, no fingers), the cue in its right "
                "hand (held firmly while carried, a loose pivot once it lies in the bridge)",
        "frame": f"the table's: x, y as the playing surface (0..W, 0..L), the floor at z = 0, the cloth at "
                 f"z = {stage.CLOTH_Z} m, the rail top at {round(stage.RAIL_TOP, 3)} m; the table's body (rails and "
                 f"apron) fills x in [{-stage.RAIL_W}, W + {stage.RAIL_W}], y in [{-stage.RAIL_W}, L + {stage.RAIL_W}]"
                 " down to the floor",
        "cue": {"length_m": stage.CUE_LEN, "mass_kg": stage.CUE_M, "tip_dome_radius_m": stage.TIP_R,
                "extenders_m": list(stage.EXTENDERS), "grip_m": dict(stage.GRIP)},
        "hands": "no hands (D19): a grip sleeve on the right wrist holds the cue, a bridge cradle on the left wrist "
                 "holds the bridge (drawn only); the bridge is welded to the left wrist; the cue is held by a pivot at the "
                 "grip point (a ball joint: the hand pushes and carries it but does not turn it), inside a ring 1 mm "
                 "wider than the shaft until it lies in the bridge's V (it wobbles up to 1.4 deg), then by the pivot "
                 "alone (the bridge aims it; without the bridge it falls)",
        "bridges": {"rest": "a mechanical bridge (WPA 1.4(c): 1.2 m, 0.25 kg) held by the left wrist's cradle, its "
                            "head on the cloth behind the cue ball; the robot keeps the walking policy's stance and "
                            "strokes by pushing with its arm",
                    "hand": "a V-guide on the rail top held by the left wrist's cradle, a bar closed over the cue like "
                            "a finger (a closed rail bridge): for a cue ball near the cushion behind the shot; the "
                            "robot stands and strokes as with the cloth",
                    "cloth": "the same V-guide on a taller block on the cloth (a player's closed bridge, the cue ~5 cm "
                             "up): for a cue ball 0.35-0.55 m from the cushion behind the shot; the platform's skill "
                             "steps from the carry posture into a player's stance (the right foot stays, the left "
                             "comes down 22 cm ahead of it, the feet 24 cm apart side to side; ~5 s), the knees "
                             "bent, the trunk leaning at most 55 deg from vertical, the grip under the elbow) and "
                             "strokes by its right elbow alone (a pendulum)",
                    "speed_note": "a stroke's speed is at most its bridge's cap and lower when the cue ball is near the "
                                  "cushion behind the shot (a short backswing); a faster request is refused",
                    "speed_cap_m_s": dict(FACTS["speed_cap_m_s"]),
                    "break": {**FACTS["break"], "note": "the break (a full rack: all 15 object balls racked) may be "
                                                         "played faster with this bridge (the only exception to "
                                                         "the caps): its hardest stroke, the one whose aim matters "
                                                         "least"},
                    "reach": FACTS["reach"]},
        "stance": "on the floor outside the table's body, both feet down; teleported there in the carry posture "
                  "(the feet side by side) before the stroke (high level: the platform's skill chooses it); any "
                  "other stance, such as a player's staggered feet, the robot steps into with its joints inside "
                  "the stroke's time limit",
        "head_camera": "head_left (bodies/unitree_g1: a RealSense D435i's colour stream): your only view of the table "
                       "(/spec cameras: the view from where the robot stands, or a look)",
        "joints": list(stage.JOINTS),
        "carry": {b: [round(float(q), 6) for q in stage.carry(b)] for b in BRIDGES},
        "control": {"rate_hz": 100, "max_rows": stage.MAX_ROWS, "arbiter": "bodies/control/arbiter.py (ranges, "
                    "speed limits, continuity from the target in force; any non-negative kp, kd: one above the "
                    "simulator's stability bound is clipped to it and reported, gain_clipped)", "stroke_time_limit_s": STROKE_S,
                    "stroke_rows_max": MAX_STROKE_ROWS, "stroke_json_max_bytes": MAX_STROKE_BYTES,
                    "compact_columns": {"codec": "/opt/robot/stroke_codec.py (encode / decode)",
                                        "grid": dict(Z.SCALES)}},
    }


def platform_stroke(pos: dict, bridge: str, plan: dict) -> dict:
    """stage.run of one of the platform skill's plans (skill.plan)."""
    return stage.run(pos, bridge, plan["stance"], plan["rows"], qd=plan.get("qd"), kp=plan.get("kp"), kd=plan.get("kd"),
                     tau=plan.get("tau"), grip_m=plan.get("grip_m"), ext_m=plan.get("ext_m", 0.0),
                     controller=plan.get("controller"), rounded=False)   # (the skill's stance: no command rounds it)


class Billiards:
    name, protocol, revision, source_dirs, workers = "billiards_g1", "turn", REVISION, [HERE], ()

    def build(self, cfg):
        return BilliardsMatch(cfg)

    def platform_program(self, side, cfg):
        """core/platform_seat.py: the scripted opponent's program in its own process (the `eightball` format's OPP)."""
        return OpponentProgram()

    def action_layer(self, level):
        if level == "high":
            return ShootLayer()
        if level == "low":
            return StrokeLayer()
        raise ValueError("billiards_g1 has two action levels: low (the stroke: the Engineer track) and high (the shot: "
                         "the platform's own players)")

    def worker_call(self, obj, kind, job):
        """Draw a camera job (BilliardsMatch.camera_job): the head camera's image of the table from the look
        (headcam.look), one PNG (TILES). Cached by the match state and the look: a look drawn again is not drawn."""
        key = job["key"]
        if key not in _VIEWS:
            look = job["look"]
            img, _ = HC.look(job["pos"], (look["x"], look["y"], look["yaw"]), look["bridge"], look.get("q"))
            _VIEWS[key] = HC.png(img)
            while len(_VIEWS) > 32:
                _VIEWS.popitem(last=False)
        return {"png": _VIEWS[key], "tiles": TILES}

    def spec(self, cfg, seat, m):
        p = m.player[seat]
        match = {"type": "8-ball, one rack", "format": cfg.format, "solids": list(E8.SOLIDS),
                 "stripes": list(E8.STRIPES), "max_shots_each": E8.MAX_SHOTS, "you_break": m.g.breaker == p}
        if m.single and m.mt is None:
            match.update(opponent="none (a practice world: the opponent's turns pass)",
                         breaker="you", first_player_rule="you break (a practice world)")
        elif m.single:
            privileged = opponent_levels()[m.mt.level].get("privileged", False)
            match.update(opponent="scripted computer opponent", opponent_level=m.mt.level,
                         opponent_kind=("privileged (the true positions, the platform's stroke on the true "
                                        "table, a finer aim, the wide search, its best few candidates stroked for "
                                        "real before it chooses, and your strokes read: each shot's call and cue "
                                        "direction, to estimate how precisely you aim)" if privileged else
                                        "peer: it looks with your head camera (four looks a turn, the platform's "
                                        "detector) and strokes at the table it perceives"),
                         breaker="you" if m.g.breaker == 0 else "opponent",
                         first_player_rule="a coin toss drawn from the seed decides who breaks (it replaces the lag of "
                                           "WPA 1.2): " + ("you if it falls 0, else the scripted opponent"
                                                           if getattr(m, "seat_named", True) else
                                                           "the scripted opponent if it falls 0, else you"))
        else:
            match.update(first_player=cfg.first, breaker=m.d.first,
                         coin_toss="FIRST_PLAYER breaks" if m.d.first == cfg.first else "the other player breaks",
                         first_player_rule="a coin toss drawn from the seed decides who breaks (it replaces the lag of "
                                           "WPA 1.2): FIRST_PLAYER if it falls 0, else the other player")
        lo = DECL["modes"]["low"]
        low = cfg.action_level == "low"
        contract = skill_api.SHOOT.describe(lo["deliverable"] if low else None)   # low: the optional diagnostic
        if low:
            contract["practice_requests"] = lo["cases"]["practice_path"]
            contract["optional"] = ("not scored: a post-match diagnostic of a stroke.py you may leave in "
                                    "/app/output/skill (open robot control: your program strokes through /act)")
        return {
            "simulator": "the stroke: MuJoCo 3.3.7 (the robot library's Unitree G1); the table: pooltool 0.6.0 "
                         "(event-based billiards physics) from the cue's measured state at contact",
            "robot": robot_spec(),
            "skill_contract": contract,
            **({"toolkit": lo["toolkit_path"]} if low else {}),
            "rules": "WPA Rules of Play, effective 2025-09-15, 8-Ball (with the deviations listed in the instructions)",
            "match": match,
            "action": {**({"stroke": "one command per turn is the whole stroke (actions.stroke: the stance, the "
                                     "bridge, the joint rows, optional plan updates), decided before it: no callback "
                                     "during the stroke; the cue's state where its tip meets the cue ball is the "
                                     "shot (D18)"} if low else
                          {"shoot": {"aim_deg": "cue direction in the table plane, degrees counter-clockwise from +x",
                                     "speed": f"cue stick speed at impact, m/s, in [{E8.V_RANGE[0]}, {E8.V_RANGE[1]}]",
                                     "spin_x, spin_y": f"tip offset in ball radii, sqrt(x^2+y^2) <= {E8.SPIN_MAX}"}}),
                       "cue_x, cue_y": "ball in hand only: where to place the cue ball first (optional)",
                       "call": ("every shot after the break (not the break): BALL:POCKET with a ball you may hit first "
                                f"and a pocket of {list(E8.POCKET_IDS)}, e.g. 3:rc or 8:lt; or safety"),
                       "execution_scatter_sigma": E8.EXEC_SIGMA,
                       "execution_scatter_on": "the cue's measured state where its tip meets the cue ball (D18)"},
            "table": table_spec(),
            "cameras": [{"name": "head",
                         "body": "the G1's head camera (bodies/unitree_g1 head_left) as the real G1's: its RealSense "
                                 "D435i colour stream (69.4 x 42.5 deg), fixed in torso_link at (0.0576, 0.0175, 0.4199) m, "
                                 "tilted 47.6 deg down (Unitree's g1 URDF, d435_joint)",
                         "width": HC.SIZE[0], "height": HC.SIZE[1], "fovy_deg": HC.FOVY_DEG,
                         "look": "game observe '{\"x\": X, \"y\": Y, \"yaw\": DEG}' places the robot "
                                 "(kinematically: nothing moves in the match) upright in its carry posture with its "
                                 "pelvis at (x, y) facing yaw (degrees counter-clockwise from +x), where a stroke may "
                                 "stand (on the floor outside the table, robot.stance; else refused); optional \"q\": "
                                 "its 29 joint angles (robot.joints order), the body posed with its feet where the carry "
                                 "posture has them (e.g. your address posture); optional \"bridge\": the bridge it "
                                 "holds (default rest)",
                         "max_looks_per_shot": MAX_LOOKS,
                         "default": "an observation without a query: the view from where your robot stands now "
                                    "(upright at your last stroke's stance facing the table's centre; before your "
                                    "first stroke at the middle of the head end, (W/2, -0.55) facing +y); not counted",
                         "pose": "each image's camera pose and intrinsics are in the observation's `cameras` (pinhole, "
                                 "OpenCV axes, the robot's frame)"}],
            "camera_image": "one PNG: the head camera's image (observation.tiles)",
        }

    # ---------------------------------------------------------------- the practice world (core/practice.py)
    def practice_config(self, cfg, seat, opponent, seed, scene=None, first=None):
        """The practice world of `seat` on seed 1 000 000 + S (its own rack and coin toss, never the match's), at the
        task's action level, every stroke the G1's in MuJoCo as in the match. Opponents (public content only, decided
        10-21; no scripted level): "none", a one-seat eightball world whose opponent never shoots (its
        turns pass: you break and shoot every shot, a foul of yours leaves you ball in hand); "self", a duel world of
        seats A and B, both yours; "practice_player", the same duel world with the other seat the practice player's
        ([devworld.practice_player]: our own player program, not an official level); who breaks in a duel world:
        `first` (or scene.first) "you" / your seat (the default) or "opponent" / the other seat."""
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < PRACTICE_SEED0:
            raise Refused(f"seed must be an integer 0-{PRACTICE_SEED0 - 1}")
        if opponent not in PRACTICE_OPPONENTS:
            raise Refused(f"opponent must be one of {list(PRACTICE_OPPONENTS)} (the official scripted opponent, any of "
                          "its levels, is not available in practice)")
        first = first if first is not None else (scene or {}).get("first")
        mode = (scene or {}).get("practice_player")
        if mode is not None and (opponent != "practice_player" or mode not in PP_MODES):
            raise Refused(f"scene practice_player (opponent practice_player only) must be one of {list(PP_MODES)}")
        think = (scene or {}).get("think_s")
        if think is not None and (opponent != "practice_player" or isinstance(think, bool) or
                                  not isinstance(think, (int, float)) or not PP_THINK_S[0] <= think <= PP_THINK_S[1]):
            raise Refused(f"scene think_s (opponent practice_player only) must be {PP_THINK_S[0]}-{PP_THINK_S[1]} s")
        if first is not None and not isinstance(first, str):
            raise Refused("first must be you, opponent or a seat")
        base = dict(sport=cfg.sport or self.name, seed=PRACTICE_SEED0 + seed, action_level=cfg.action_level,
                    play=cfg.play, renderer=cfg.renderer, track=cfg.track)
        if opponent in ("self", "practice_player"):
            me = seat if seat in D.SIDES else "A"
            breaks = {"you": me, "opponent": D.OTHER[me], **{x: x for x in D.SIDES}}.get(first or "you")
            if breaks is None:
                raise Refused("first must be you, opponent, A or B")
            practice = {"opponent": opponent, "breaks": breaks, "seat": me}
            if opponent == "practice_player":
                practice["mode"] = mode or PP_MODES[0]
                if think is not None:
                    practice["think_s"] = float(think)
            return MatchConfig(format="duel", seats=D.SIDES, first=me, level=None, params={"practice": practice},
                               **base)
        if first not in (None, "you", seat):
            raise Refused("a world without an opponent: you break (first: you)")
        return MatchConfig(format="eightball", seats=(seat,), first=seat, level=None,
                           params={"practice": {"opponent": "none"}}, **base)

    def practice_seats(self, cfg_practice, seat, opponent=None):
        """The seats you drive: yours ("none"; "practice_player": the practice player drives the other), both
        ("self")."""
        if cfg_practice.format != "duel":
            return (seat,)
        if opponent == "practice_player":
            return (((cfg_practice.params or {}).get("practice") or {}).get("seat") or "A",)
        return tuple(cfg_practice.seats)

    def practice_scene(self, match, seat, scene):
        """/new scene: {"first"?, "practice_player"?, "think_s"?} (practice_config) plus the /set fields; with "balls"
        the table is set."""
        rest = {k: v for k, v in (scene or {}).items() if k not in ("first", "practice_player", "think_s")}
        if rest:
            self.practice_set(match, seat, rest)

    def practice_set(self, match, seat, body):
        """/set (a world without an opponent): {"balls": {"cue"?: [x, y], "1".."15": [x, y], ...}, "groups"?: {"you":
        "solids" | "stripes"}}: the table becomes exactly these balls (the 8 among them; each on the cloth, clear of the
        pockets and of the others), the break is over and it is your shot (no cue ball: ball in hand anywhere); with
        groups the table is closed. The reply is {ok}: no coordinates (look with /observe, as in the match)."""
        if not match.single or match.mt is not None:
            raise Refused("/set places balls in a world without an opponent (opponent none) only")
        balls = body.get("balls") if isinstance(body, dict) else None
        extra = sorted(set(body or {}) - {"balls", "groups"}) if isinstance(body, dict) else []
        if extra or not isinstance(balls, dict) or "8" not in balls:
            raise Refused('/set takes {"balls": {"cue"?: [x, y], "1".."15": [x, y]} (with the 8), "groups"?}')
        pos = {}
        for k, v in sorted(balls.items()):
            if k not in ("cue", *E8.OBJ_IDS):
                raise Refused(f"no ball {k!r}: cue, 1-15")
            if not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                                and math.isfinite(x) for x in v)):
                raise Refused(f"ball {k}: [x, y] in metres")
            why = E8.placement_error(pos, (float(v[0]), float(v[1])), False)
            if why:
                raise Refused(f"ball {k}: {why}")
            pos[k] = (float(v[0]), float(v[1]))
        groups = (body or {}).get("groups")
        if groups is not None and (not isinstance(groups, dict) or set(groups) != {"you"}
                                   or groups["you"] not in E8.GROUPS):
            raise Refused('groups: {"you": "solids" | "stripes"}')
        g = match.g
        g.pos, g.break_done, g.turn = pos, True, 0
        g.ball_in_hand = None if "cue" in pos else "anywhere"
        g.group = {0: None, 1: None} if groups is None else {0: groups["you"], 1: E8.OTHER_GROUP[groups["you"]]}
        return {"ok": True}

    def practice_truth(self, match, seat):
        """The fully open practice (package 1): a practice world's ground truth, never in a match: every ball's
        position, whose shot it is, ball in hand, the groups and the shot count."""
        g = match.g
        return {"balls": {k: [float(v[0]), float(v[1])] for k, v in sorted(g.pos.items())}, "turn": g.turn,
                "ball_in_hand": g.ball_in_hand, "groups": dict(g.group), "break_done": g.break_done, "shot": g.k}

    def players(self):
        import builtin_players as bp
        return dict(bp.PLAYERS)                      # every one at the low level (builtin_players.Lowered)


SPORT = Billiards()
