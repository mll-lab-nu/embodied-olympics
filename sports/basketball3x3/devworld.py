"""Practice worlds of basketball3x3 (the practice service, core/practice.py; sport.toml [devworld]; plugin.py's practice
hooks call this module). Public (sport.toml [package] shared_physics): it imports the world, the court and numpy only,
never the scripted team (coach.py) or the reference (builtin_players.py).

A practice world is the match's own world (BasketballMatch on a practice config: the same court, robots, open control,
referee, cameras and check balls) with the world seed 1 000 000 + S (S the practice seed). Your robots are exactly the
match's: plain joint PD at the default gains holds them at every placement until your commands replace it, there is
no walking or balance controller (walk and release refused), nobody lifts a fallen robot during live play. One of:

  opponent "none"             format match's world with your team alone: the other team is NOT built (World mode
                              "A" / "B": not in the world, the cameras or the referee; no scripted team), so every
                              check ball is yours (16, each ended by a basket or a stoppage, as in the match)
  opponent "practice_player"  the duel's world (seats A, B): the practice player (sport.toml [devworld.practice_player],
                              practice_player/ in its own container, core/practice_player.py) plays the other team
                              through that team's own observation and the same action layer; its robots walk on the
                              robot library's FALCON (the platform side's, as the scripted levels' robots do); its seat's
                              observation carries the ball's true state (referee.practice_truth, declared truth_state),
                              yours never does
  opponent "self"             the duel's world with both teams yours (acts {"A": [...], "B": [...]}), both plain

You keep your seat's team letter (A blue, B red). The official levels L1-L3 and the reference are never a practice
opponent (decided 10-21). Who takes the first check ball: /new "first" (you | opponent | A | B), else by the practice
seed (even: you, odd: the opponent; opponent none: always you). A stoppage restarts at once (no reviews). /set (and
/new's scene) places robots and the ball as a referee placement, or calls the match's check ball.
"""
from __future__ import annotations

import dataclasses
import math

import mujoco
import numpy as np

import court as C
import world as W

SEED0 = 1_000_000  # practice world seed = SEED0 + S, S in [0, SEED0) (core/practice.py SEED_BASE)
PP = "practice_player"  # the practice player's opponent name (the framework's, every sport)
OPPONENTS = ("none", PP, "self")
FORMATS = ("match", "duel")
PP_MODES = ("truth", "camera")  # scene {"practice_player": ...}: truth (default: the ball's true state) | camera
SET_KEYS = ("check", "robots", "opponents", "ball", "shot_clock_s")
SCENE_KEYS = ("first", PP, *SET_KEYS)
MARGIN = 0.3  # a placed robot's pelvis at least this far inside the lines
MIN_GAP = 0.7  # placed robots at least this far from every other robot (pelvis to pelvis)
BALL_GAP = 0.35  # a placed ball below BALL_HIGH at least this far from every robot's pelvis (xy)
BALL_HIGH = 1.5
V_MAX = 15.0  # a placed ball's speed at most this (m/s)
Z_MAX = 6.0


class Refused(Exception):
    """Raised as core.sport.Refused by the plugin (passed in: this module is importable without the core)."""

    def __init__(self, msg, code=400):
        super().__init__(msg)
        self.code = code


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ================================================================================================ configs
def practice(cfg) -> dict:
    """The practice world's declaration in cfg.params ({} in a match: RO_PARAMS never carries the key)."""
    return (cfg.params or {}).get("practice") or {}


def opponent_of(cfg) -> str | None:
    """The practice world's opponent (None: a match)."""
    return practice(cfg).get("opponent")


def pp_team(cfg) -> str | None:
    """The team the practice player plays in a practice world against it (the team that is not yours), else None."""
    pr = practice(cfg)
    if pr.get("opponent") != PP:
        return None
    return W.OTHER[pr.get("seat") if pr.get("seat") in W.TEAMS else "A"]


def pp_mode(cfg) -> str | None:
    """The practice player's mode in its practice world (scene practice_player; default truth), else None."""
    return (practice(cfg).get("mode") or PP_MODES[0]) if pp_team(cfg) else None


def world_mode(cfg) -> str:
    """The World mode: "3v3", or your team alone (opponent none: the other team is not built)."""
    pr = practice(cfg)
    return pr.get("seat") if pr.get("opponent") == "none" and pr.get("seat") in W.TEAMS else "3v3"


def robots(cfg) -> tuple[str, ...]:
    """The robots the world builds (the scene the cameras draw has the same)."""
    return W.MODES[world_mode(cfg)]


def _first(first, scene, me, seed, refused):
    f = first if first is not None else (scene or {}).get("first")
    if f is None:
        return me if int(seed) % 2 == 0 else W.OTHER[me]
    if f not in ("you", "opponent", "A", "B"):
        raise refused("first must be you, opponent, A or B")
    return {"you": me, "opponent": W.OTHER[me]}.get(f, f)


def config(cfg, seat, opponent, seed, scene, first=None, refused=Refused):
    """The practice world's MatchConfig from the match's (core.serve.config_from_env in the practice container)."""
    if cfg.format not in FORMATS:
        raise refused(f"no practice worlds for the {cfg.format} format (practice: the coach formats match and duel)")
    if opponent not in OPPONENTS:
        raise refused(f"opponent must be one of {list(OPPONENTS)} (the official levels L1-L3 and the reference are "
                      "never a practice opponent)")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < SEED0:
        raise refused(f"seed must be an integer in [0, {SEED0})")
    if scene is not None and not isinstance(scene, dict):
        raise refused("scene must be a JSON object")
    extra = set(scene or {}) - set(SCENE_KEYS)
    if extra:
        raise refused(f"scene: unknown field(s) {sorted(extra)}; it takes first, practice_player (opponent "
                      f"practice_player) and the /set fields {list(SET_KEYS)}")
    mode = (scene or {}).get(PP)
    if mode is not None and (opponent != PP or mode not in PP_MODES):
        raise refused(f"scene.practice_player: one of {list(PP_MODES)} (default {PP_MODES[0]}), opponent "
                      "practice_player only")
    me = seat if seat in W.TEAMS else "A"
    params = {k: v for k, v in (cfg.params or {}).items() if k != "practice"}
    base = dict(seed=SEED0 + int(seed), level=None, sides=None, robots=None, platform=None, platform_seat=None)
    if opponent == "none":
        f = _first(first, scene, me, 0, refused)  # (no first given: yours, whatever the seed)
        if f != me:
            raise refused("opponent none: your team is alone on the court, so every check ball is yours (first: you)")
        return dataclasses.replace(cfg, format="match", seats=(me,), first=me,
                                   params={**params, "practice": {"opponent": "none", "seat": me}}, **base)
    pr = {"opponent": opponent, "seat": me, **({"mode": mode} if mode else {})}
    return dataclasses.replace(cfg, format="duel", seats=("A", "B"), first=_first(first, scene, me, seed, refused),
                               params={**params, "practice": pr}, **base)


def seats(cfg_p, seat) -> tuple[str, ...]:
    """The seats you control in a practice world: yours (your team letter); both in a "self" world."""
    pr = practice(cfg_p)
    if pr.get("opponent") == "self":
        return ("A", "B")
    return (pr.get("seat") or (seat if seat in W.TEAMS else "A"),)


# ================================================================================================ the practice player
def pp_truth(w) -> dict:
    """What the practice player's seat reads besides the match's observation (declared: sport.toml
    [devworld.practice_player] truth_state): the ball's true position and velocity now, in the court's frame."""
    return {"ball": [round(float(x), 5) for x in w.ball_pos()], "ball_v": [round(float(x), 5) for x in w.ball_vel()]}


# ================================================================================================ /set
def _xy(v, what, refused, margin=MARGIN):
    if not isinstance(v, (list, tuple)) or len(v) != 2 or not all(_num(c) for c in v):
        raise refused(f"{what} must be [x, y] (numbers, metres)")
    x, y = float(v[0]), float(v[1])
    if not C.in_court(x, y, margin):
        raise refused(f"{what} must lie inside the lines with a {margin:g} m margin: {C.BASE_X + margin:.3f} < x < "
                      f"{C.TOP_X - margin:.3f}, |y| < {C.HALF_W - margin:.2f}")
    return x, y


def _yours(seat, cfg) -> str:
    """Your team in the world (a "self" world: /set's robots are team A's, opponents team B's)."""
    pr = practice(cfg)
    if pr.get("opponent") == "self":
        return "A"
    return pr.get("seat") or (seat if seat in W.TEAMS else "A")


def set_(m, seat, body, refused=Refused) -> dict:
    """/set {"check": "you" | "opponent"} alone, or any of {"robots", "opponents", "ball", "shot_clock_s"} (sport.toml
    [devworld] set). -> {"ok": true, "placed": [...]} (what was placed, as sent; nothing derived)."""
    w = m.w
    if w.done:
        raise refused("this practice world is over: close it and open a new one", 409)
    if w.stopped:
        raise refused("the world is stopped (a stoppage): step once, then set", 409)
    if not isinstance(body, dict):
        raise refused("the /set body must be a JSON object")
    body = {k: v for k, v in body.items() if k != "id"}
    extra = set(body) - set(SET_KEYS)
    if extra:
        raise refused(f"unknown field(s) {sorted(extra)}; /set takes {list(SET_KEYS)}")
    if not body:
        raise refused("nothing to set: give check, or robots, opponents, ball (shot_clock_s with a held ball)")
    me = _yours(seat, m.cfg)
    them = W.OTHER[me]
    alone = not w.team_robots[them]
    if "check" in body:
        if len(body) > 1:
            raise refused("check goes alone (the match's check ball places every robot and the ball)")
        c = body["check"]
        if c not in ("you", "opponent"):
            raise refused("check must be you or opponent")
        if c == "opponent" and alone:
            raise refused("opponent none: the other team is not on the court (check: you)", 409)
        _check_ball(w, me if c == "you" else them)
        return {"ok": True, "placed": [f"check {c}"]}

    placements, placed = {}, []
    for key, team in (("robots", me), ("opponents", them)):
        if key not in body:
            continue
        if key == "opponents" and alone:
            raise refused("opponent none: the other team is not on the court (no opponents to place)", 409)
        g = body[key]
        if not isinstance(g, dict) or not g:
            raise refused(f'{key} must be {{"1": {{"xy": [x, y], "yaw": a}}, ...}}')
        for ent, p in g.items():
            r = f"{team}{ent}"
            if r not in w.team_robots[team]:
                raise refused(f"{key}: no robot {ent!r} (robots 1, 2, 3)")
            if not isinstance(p, dict) or not p.get("xy") or set(p) - {"xy", "yaw"}:
                raise refused(f'{key}.{ent} must be {{"xy": [x, y], "yaw": a}} (yaw optional: facing the ring)')
            x, y = _xy(p["xy"], f"{key}.{ent}.xy", refused)
            yaw = p.get("yaw", math.atan2(-y, -x))
            if not _num(yaw):
                raise refused(f"{key}.{ent}.yaw must be a number (rad)")
            placements[r] = (x, y, float(yaw))
            placed.append(f"{key}.{ent}")
    xy = {r: tuple(w.xy(w.idx[r])) for r in w.robots}
    xy.update({r: p[:2] for r, p in placements.items()})
    who = lambda r: "yours" if r[0] == me else "theirs"  # noqa: E731
    for r in placements:
        for o in w.robots:
            if o != r and math.dist(xy[r], xy[o]) < MIN_GAP and not (o in placements and o < r):
                raise refused(f"robots {r[1]} of {who(r)} and {o[1]} of {who(o)} would stand "
                              f"{math.dist(xy[r], xy[o]):.2f} m apart (at least {MIN_GAP} m)")

    ball = None
    if "ball" in body:
        b = body["ball"]
        if not isinstance(b, dict) or len(b) == 0:
            raise refused('ball must be {"holder": "1" | "o1"}, {"xy": [x, y]} or {"pos": [x, y, z], "v": [vx, vy, vz]}')
        if "holder" in b:
            if set(b) != {"holder"}:
                raise refused('ball: {"holder": "1" | "2" | "3" (yours) | "o1" | "o2" | "o3" (theirs)} alone')
            h = str(b["holder"])
            r = f"{them}{h[1:]}" if h[:1] == "o" else f"{me}{h}"
            if r not in w.robots or len(h) not in (1, 2):
                raise refused('ball.holder must be "1", "2", "3" (yours)' + ("" if alone else ' or "o1", "o2", "o3" (theirs)'))
            if w.fallen[r] is not None and r not in placements:
                raise refused("ball.holder: that robot has fallen (place it too)", 409)
            ball = ("holder", r)
            placed.append(f"ball holder {h}")
        elif "xy" in b:
            if set(b) != {"xy"}:
                raise refused('ball: {"xy": [x, y]} alone (at rest on the floor)')
            x, y = _xy(b["xy"], "ball.xy", refused, margin=0.1)
            ball = ("free", np.array([x, y, C.BALL_R]), np.zeros(3))
            placed.append("ball xy")
        elif "pos" in b:
            if set(b) - {"pos", "v"}:
                raise refused('ball: {"pos": [x, y, z], "v": [vx, vy, vz]} (v optional)')
            p, v = b["pos"], b.get("v", [0.0, 0.0, 0.0])
            if not isinstance(p, (list, tuple)) or len(p) != 3 or not all(_num(c) for c in p):
                raise refused("ball.pos must be [x, y, z] (numbers, metres)")
            if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(_num(c) for c in v):
                raise refused("ball.v must be [vx, vy, vz] (numbers, m/s)")
            _xy(p[:2], "ball.pos", refused, margin=0.0)
            if not C.BALL_R <= p[2] <= Z_MAX:
                raise refused(f"ball.pos z must be in [{C.BALL_R}, {Z_MAX}] m")
            if float(np.linalg.norm(v)) > V_MAX:
                raise refused(f"|ball.v| must be at most {V_MAX:g} m/s")
            why = _ball_in_hoop(p)
            if why:
                raise refused(f"ball.pos {why}")
            ball = ("free", np.array(p, float), np.array(v, float))
            placed.append("ball pos")
        else:
            raise refused('ball must be {"holder": ...}, {"xy": [x, y]} or {"pos": [x, y, z], "v": [vx, vy, vz]}')
    elif w.holder is not None and w.holder in placements:  # a placed holder keeps the ball (a new hold, carry pose)
        ball = ("holder", w.holder)
    if ball is not None and ball[0] == "free" and ball[1][2] < BALL_HIGH:
        for r, p in xy.items():
            if math.dist(p, ball[1][:2]) < BALL_GAP:
                raise refused(f"the ball would be inside robot {r[1]} of {who(r)} (at least {BALL_GAP} m from a "
                              f"robot's pelvis below {BALL_HIGH} m)")
    s = body.get("shot_clock_s")
    if s is not None:
        if ball is None or ball[0] != "holder":
            raise refused("shot_clock_s goes with a held ball (ball.holder)")
        if not _num(s) or not 1.0 <= float(s) <= W.SHOT_CLOCK_S:
            raise refused(f"shot_clock_s must be a number in [1, {W.SHOT_CLOCK_S:g}]")
    if not placements and ball is None:
        raise refused("nothing to set: give check, or robots, opponents, ball")
    _restart(w, placements, ball, s)
    return {"ok": True, "placed": placed}


def _ball_in_hoop(p) -> str | None:
    """Why a ball placed at p would overlap the ring or the board (None: it does not)."""
    x, y, z = (float(c) for c in p)
    ring = math.hypot(math.hypot(x, y) - C.RIM_R - C.RIM_TUBE, z - C.RIM_Z)
    if ring < C.BALL_R + C.RIM_TUBE + 0.01:
        return "overlaps the ring"
    bx = C.BOARD_X - C.BOARD_THICK / 2
    if (abs(x - bx) < C.BALL_R + C.BOARD_THICK / 2 + 0.01 and abs(y) < C.BOARD_HALF[0] + C.BALL_R
            and abs(z - (C.BOARD_Z0 + C.BOARD_HALF[1])) < C.BOARD_HALF[1] + C.BALL_R):
        return "overlaps the backboard"
    return None


def _check_ball(w, team):
    """The match's check ball for `team` (World._check_ball: every robot placed, the ball live after CHECK live_s),
    its layout drawn from a practice stream of its own (practice_check<n>), never the next match check ball's."""
    w.practice_checks = getattr(w, "practice_checks", 0) + 1
    own, n = w.stream, w.practice_checks
    w.stream = lambda name: own(f"practice_{name}_{n}")
    try:
        w._check_ball(team, "practice")
    finally:
        w.stream = own


def _restart(w, placements, ball=None, shot_clock_s=None):
    """/set's placements, a referee placement with _check_ball's resets. placements: {robot: (x, y, yaw)}, each placed
    standing as the referee places it (World.place: a plain robot held by plain PD, the practice player's on FALCON
    fresh); ball: None (the ball stays as it is), ("holder", robot) (in that robot's closed right hand in the carry
    pose: possession to its team, cleared, the shot clock at shot_clock_s (default SHOT_CLOCK_S), live after CHECK
    live_s, a new hold that may dribble) or ("free", pos, v) (the ball at pos with velocity v, no spin, nobody's
    possession, live at once, the loose-ball count from 0). The score and the check-ball schedule are unchanged."""
    m, d = w.m, w.d
    if ball is not None:
        w.release_all()
    for r, (x, y, yaw) in placements.items():
        w.place(r, float(x), float(y), float(yaw))
    if ball is None:
        mujoco.mj_forward(m, d)
        return
    w.contacts, w.steal_free_k = [], 0
    if ball[0] == "holder":
        r = ball[1]
        w.hand_ball(r)
        w.live_k = w.k + int(round(W.CHECK["live_s"] / W.CONTROL_DT))
        w.possession, w.cleared = r[0], True
        s = W.SHOT_CLOCK_S if shot_clock_s is None else float(shot_clock_s)
        w.shot_clock_k = int(round((W.SHOT_CLOCK_S - s) / W.CONTROL_DT))
        w.shot_clock_on, w.rim_touched = True, False
        w.last_throw, w.last_touch = None, r
    else:
        _, pos, v = ball
        d.qpos[w.bq : w.bq + 3] = pos
        d.qpos[w.bq + 3 : w.bq + 7] = (1, 0, 0, 0)
        d.qvel[w.bv : w.bv + 3] = v
        d.qvel[w.bv + 3 : w.bv + 6] = 0.0
        w.live_k = w.k
        w.possession, w.cleared = None, True
        w.shot_clock_k, w.shot_clock_on, w.rim_touched = 0, True, False
        w.last_throw, w.last_touch = None, None
    w.loose_k = w.lodged_k = 0
    w.in_net, w.from_below = False, False
    if ball[0] == "holder":  # the referee handed the ball to that robot (the players' events say whose it is)
        w.event("handed", robot=ball[1], team=ball[1][0], why="practice_set")
    else:
        w.event("practice_set", ball="free")
    mujoco.mj_forward(m, d)


def scene(m, seat, sc, refused=Refused) -> None:
    """/new's scene: {"first"?, "practice_player"? (read by config), and any /set fields}: the /set applied at the
    start."""
    body = {k: v for k, v in (sc or {}).items() if k not in ("first", PP)}
    if body:
        set_(m, seat, body, refused)
