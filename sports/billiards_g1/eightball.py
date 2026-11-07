"""American 8-ball (one rack) on pooltool 0.6.0: rack, shot simulation, rules, the single-player match (Match); the
scripted opponent it plays (levels 1-3) is eightball_opponent.py (private: never in the practice sandbox).

billiards_g1: copied from billiards (billiards-3); the only change is the stroke. A Unitree G1 strokes the cue in
MuJoCo (stage.py, driven by plugin.py through `Game.execute`); the cue's state where its tip meets the cue ball
(pooltool's V0, phi, theta, a, b) is measured there and pooltool plays the table from it, as before. A stroke that
touches a ball (WPA 3.6) or does not reach the cue ball within the shot clock (WPA 3.14) is a foul and moves no ball.

Physics: pooltool's event-based solver (deterministic, float64) on its default 7-ft pocket table; every shot starts
from the resting positions. Shot facts (first ball hit, balls pocketed and their pockets, cushion contacts) come from
pooltool's events through the helpers of pooltool.ruleset.utils (the same ones pooltool's own eight_ball ruleset
uses). The rules are implemented here, not by pooltool.ruleset.eight_ball (which is tied to pooltool's own game loop).
They follow the WPA Rules of Play, effective 2025-09-15 (https://wpapool.com/wp-content/uploads/2025/09/2025.09.15-WPA-Rules.pdf):
section 4 (8-Ball), the fouls of section 3 and the general rules of section 1, with the deviations listed in the README
and the prompt.

A game is a pure function of the seed, who breaks and the sequence of decisions (deterministic replay, state_sha()).
"""
from __future__ import annotations

import copy
import hashlib
import math

import numpy as np
import pooltool as pt
from pooltool.events import EventType
from pooltool.ruleset.utils import get_id_of_first_ball_hit

TABLE = pt.Table.default()           # 7-ft pocket table: playing surface 0.9906 x 1.9812 m
W, L = float(TABLE.w), float(TABLE.l)
R = 0.028575
HEAD_SPOT = (W / 2, L / 4)
FOOT_SPOT = (W / 2, 3 * L / 4)
HEAD_STRING_Y = L / 4                # the head string; "above the head string" (WPA 8.1): 0 < y < L/4, the line excluded
KITCHEN_SPOT = (W / 2, HEAD_STRING_Y - 0.05)   # default cue position with ball in hand above the head string
SOLIDS = tuple(str(i) for i in range(1, 8))
STRIPES = tuple(str(i) for i in range(9, 16))
OBJ_IDS = SOLIDS + ("8",) + STRIPES
GROUPS = {"solids": SOLIDS, "stripes": STRIPES}
OTHER_GROUP = {"solids": "stripes", "stripes": "solids"}
POCKETS = {k: np.array(p.center[:2], dtype=float) for k, p in TABLE.pockets.items()}
POCKET_IDS = tuple(sorted(POCKETS))
POCKET_NAMES = {"lb": "corner (x=0, y=0)", "lc": "side (x=0, y=L/2)", "lt": "corner (x=0, y=L)",
                "rb": "corner (x=W, y=0)", "rc": "side (x=W, y=L/2)", "rt": "corner (x=W, y=L)"}
# aim points a little inside each pocket's mouth (corner pockets: along the diagonal; side pockets: towards the table)
POCKET_AIM = {}
for _k in POCKETS:
    if _k in ("lc", "rc"):
        POCKET_AIM[_k] = np.array([-0.012 if _k == "lc" else W + 0.012, L / 2])
    else:
        _c = np.array([0.0 if _k[0] == "l" else W, 0.0 if _k[1] == "b" else L])
        POCKET_AIM[_k] = _c + 0.02 * np.array([1.0 if _k[0] == "l" else -1.0, 1.0 if _k[1] == "b" else -1.0]) / math.sqrt(2)

EXEC_SIGMA = {"phi_deg": 0.06, "speed_rel": 0.02, "spin": 0.01}     # every shot, both players
BRIDGE_LOAD_MIN_N = 0.5              # D21: at contact the bridge bears on the table (stage.run bridge_load_n), N
SHOT_CLOCK_S = 120.0                 # D22: a shot (from the shooter's previous one; its review inside) takes at most this, s
TABLE_V_MAX = 7.0                    # D17: the table clips the cue's speed at contact at this, m/s (V_RANGE's top is the
                                     # platform's strokes' only: a seat's own plan is limited by the robot, not by it)
MAX_VOID_SHOTS = 20                  # D10: a player's void shots a game; the next one is a counted foul (max_units is finite)
V_RANGE = (0.3, 7.0)                 # billiards_g1: plugin.py lowers the top to the robot's fastest stroke (skill.speed_cap)
BREAK_CUE_Y = 0.35                   # billiards_g1: the scripted opponent breaks from (W/2, 0.35) with the closed bridge
                                     # on the cloth at its break cap (1.75 m/s, skill.BREAK_V; nearer the rail only the hand)
SPIN_MAX = 0.5
MAX_SHOTS = 60                       # per player; then the game is decided on the balls left (see _check_cap)
RACK_JITTER = 0.002                  # rack: each ball displaced by N(0, RACK_JITTER R), gaps of 1e-3 R
# the scripted opponent's hooks (eightball_opponent.py reads them; plugin.py sets them)
REACH = None   # billiards_g1: f(cue_xy, phi_deg, balls) -> whether the robot can play that stroke (plugin.py sets
               # skill.reachable: either bridge); the scripted opponent plans only such strokes. None: every stroke
PERCEIVE = None   # billiards_g1: f(true positions) -> the positions a peer perceives in its head camera's looks (plugin.py)


# ----------------------------------------------------------------------------- rack and physics
def rack(seed: int) -> dict:
    """Standard 8-ball triangle, apex ball on the foot spot, rows towards the foot rail; the 8 in the middle of the
    third row, one solid and one stripe in the back corners, the other balls shuffled by the seed; each ball jittered
    by N(0, RACK_JITTER R). The cue ball starts on the head spot."""
    rng = np.random.default_rng([int(seed), 8])
    d = 2 * R * (1 + 1e-3)
    slots = [(r, c) for r in range(5) for c in range(r + 1)]
    xy = {s: (FOOT_SPOT[0] + (s[1] - s[0] / 2) * d, FOOT_SPOT[1] + s[0] * d * math.sqrt(3) / 2) for s in slots}
    solids, stripes = list(SOLIDS), list(STRIPES)
    rng.shuffle(solids); rng.shuffle(stripes)
    corners = [solids.pop(), stripes.pop()]
    if rng.random() < 0.5:
        corners.reverse()
    rest = solids + stripes
    rng.shuffle(rest)
    order = {(2, 1): "8", (4, 0): corners[0], (4, 4): corners[1]}
    for s in slots:
        if s not in order:
            order[s] = rest.pop()
    pos = {"cue": KITCHEN_SPOT}
    for s in slots:
        x, y = xy[s]
        pos[order[s]] = (float(x + rng.normal(0, RACK_JITTER * R)), float(y + rng.normal(0, RACK_JITTER * R)))
    return pos


def scatter(seed: int, k: int) -> tuple:
    """Shot k's scatter at contact (EXEC_SIGMA; Game.shoot draws it): (phi deg, speed relative, a, b)."""
    rng = np.random.default_rng([int(seed), 7919, int(k)])
    S = EXEC_SIGMA
    return (float(rng.normal(0.0, S["phi_deg"])), float(rng.normal(0.0, S["speed_rel"])),
            float(rng.normal(0.0, S["spin"])), float(rng.normal(0.0, S["spin"])))


def simulate(pos: dict, phi: float, V: float, a: float, b: float, continuous: bool = False, head_check: bool = False,
             theta: float = 0.0):
    """One shot from resting positions; theta: the cue's elevation (deg). head_check: also report whether the cue
    ball crossed the head string (its centre reached y > L/4) before its first contact with a ball (WPA 3.11), from
    the continuized cue-ball path."""
    balls = {k: pt.Ball.create(k, xy=(float(v[0]), float(v[1]))) for k, v in pos.items()}
    s = pt.System(cue=pt.Cue(cue_ball_id="cue"), table=TABLE, balls=balls)
    s.cue.set_state(V0=float(V), phi=float(phi) % 360.0, theta=float(theta), a=float(a), b=float(b))
    pt.simulate(s, inplace=True, max_events=20000)
    if continuous:
        pt.continuize(s, dt=1 / 30, inplace=True)
    first = get_id_of_first_ball_hit(s, cue="cue")
    t_first = None
    pocketed, pocket_of, cushion_balls, cushion_after_first = [], {}, set(), False
    for e in s.events:
        if e.event_type == EventType.BALL_BALL and t_first is None and "cue" in e.ids:
            t_first = e.time
        elif e.event_type == EventType.BALL_POCKET:
            bid = e.ids[0]
            if bid not in pocketed:
                pocketed.append(bid); pocket_of[bid] = e.ids[1]
        elif e.event_type in (EventType.BALL_LINEAR_CUSHION, EventType.BALL_CIRCULAR_CUSHION):
            cushion_balls.add(e.ids[0])
            if t_first is not None and e.time >= t_first:
                cushion_after_first = True
    new = {}
    for k, bl in s.balls.items():
        if k in pocketed:
            continue
        xy = bl.state.rvw[0][:2]
        if not (-0.05 < xy[0] < W + 0.05 and -0.05 < xy[1] < L + 0.05):   # off the table: counts as pocketed
            pocketed.append(k); pocket_of[k] = "off_table"; continue
        new[k] = (float(xy[0]), float(xy[1]))
    crossed = None
    if head_check:
        c = pt.continuize(s, dt=0.002, inplace=False)
        rvw, _st, ts = c.balls["cue"].history_cts.vectorize()
        until = t_first if t_first is not None else float(ts[-1]) if len(ts) else 0.0
        crossed = bool(np.any(rvw[(ts <= until), 0, 1] > HEAD_STRING_Y)) or float(pos["cue"][1]) > HEAD_STRING_Y
    return s, {"first_hit": first, "crossed_head_string": crossed, "pocketed": pocketed, "pocket_of": pocket_of, "positions": new,
               "object_balls_to_cushion": sorted(cushion_balls - {"cue"}), "cushion_after_first": cushion_after_first}


# Shots the physics engine cannot resolve (deviation D10): pooltool 0.6.0 occasionally fails an internal assertion
# (e.g. a cushion contact found with the ball not approaching it). The shot is simulated again from the same state
# with the cue's direction nudged by these amounts (degrees) until the engine resolves it; if none does, the shot is
# void (Game.void_shot). billiards nudged the request in plugin.guard_engine; here the stroke is measured once and
# only the table is simulated again.
AIM_NUDGES_DEG = [s * 0.001 * i for i in range(1, 31) for s in (1, -1)]   # +0.001, -0.001, +0.002, ... +-0.03 deg


def simulate_guarded(pos: dict, phi: float, V: float, a: float, b: float, theta: float, **kw):
    """simulate() under the engine-failure rule: (system, facts, retry) with retry None or the nudge used; None if
    no nudge resolves the shot (then the facts are the first error, a string)."""
    try:
        s, out = simulate(pos, phi, V, a, b, theta=theta, **kw)
        return s, out, None
    except Exception as exc:  # noqa: BLE001  (pooltool's assertion or numerical failure inside simulate)
        first_error = repr(exc)[:200]
    for nudge in AIM_NUDGES_DEG:
        try:
            s, out = simulate(pos, (phi + nudge) % 360.0, V, a, b, theta=theta, **kw)
        except Exception:  # noqa: BLE001
            continue
        return s, out, {"engine_error": first_error, "aim_nudge_deg": round(nudge, 6)}
    return None, first_error, None


def still(pos: dict) -> dict:
    """The facts of a shot in which no ball moved (a stroke fouled before its tip met the cue ball)."""
    return {"first_hit": None, "crossed_head_string": False, "pocketed": [], "pocket_of": {},
            "positions": dict(pos), "object_balls_to_cushion": [], "cushion_after_first": False}


def logged(dec: dict) -> dict:
    """A decision as the logs keep it: a low-level stroke's rows by their count and digest, not in full."""
    out = {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in dec.items()
           if kk not in ("plan", "view", "rehearse")}
    if "plan" in dec:
        raw = repr(dec["plan"]).encode()
        out["plan"] = {"rows": len(dec["plan"].get("rows") or []), "sha256": hashlib.sha256(raw).hexdigest()[:16]}
    return out


def spot_ball(pos: dict) -> tuple:
    """WPA 1.5: on the long string as close as possible to the foot spot, between the foot spot and the foot rail; if
    that is all blocked, above the foot spot (towards the head), as close as possible to it."""
    step = 2 * R + 1e-3
    for sgn in (1, -1):
        for k in range(int(L / step)):
            p = (W / 2, FOOT_SPOT[1] + sgn * k * step)
            if not (R < p[1] < L - R):
                break
            if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 2 * R + 1e-3 for q in pos.values()):
                return p
    return free_spot(pos, *FOOT_SPOT)


def free_spot(pos: dict, x: float, y: float, step: float = 0.03) -> tuple:
    """(x, y) or the nearest free point on the table's long centre line (towards the head rail first)."""
    for k in range(80):
        for sgn in ((1,) if k == 0 else (-1, 1)):
            p = (x if k == 0 else W / 2, y + sgn * k * step)
            if R < p[1] < L - R and all(math.hypot(p[0] - q[0], p[1] - q[1]) > 2 * R + 1e-3 for q in pos.values()):
                return p
    return (W / 2, 0.1)


def kitchen_spot(pos: dict) -> tuple:
    """A free point above the head string: KITCHEN_SPOT or the nearest free point across the table (then nearer the
    head rail)."""
    for dy in (0.0, -0.06, -0.12, -0.2):
        for k in range(30):
            for sgn in ((1,) if k == 0 else (-1, 1)):
                p = (KITCHEN_SPOT[0] + sgn * k * 0.03, KITCHEN_SPOT[1] + dy)
                if placement_error(pos, p, True) is None:
                    return p
    return (W / 2, 0.1)


def placement_error(pos: dict, xy, kitchen: bool) -> str | None:
    x, y = float(xy[0]), float(xy[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return "cue_x, cue_y must be finite"
    if not (R <= x <= W - R and R <= y <= L - R):
        return f"the cue ball must lie on the table: {R:.4f} <= x <= {W - R:.4f}, {R:.4f} <= y <= {L - R:.4f}"
    if kitchen and y >= HEAD_STRING_Y:
        return (f"the cue ball is in hand above the head string: place it at y < {HEAD_STRING_Y:.4f} "
                "(the head string itself is not part of that area; WPA 3.10)")
    for k, q in pos.items():
        if k != "cue" and math.hypot(x - q[0], y - q[1]) < 2 * R + 1e-4:
            return f"the cue ball would overlap ball {k}"
    for k, c in POCKETS.items():
        if math.hypot(x - c[0], y - c[1]) < float(TABLE.pockets[k].radius) + R:
            return "the cue ball would lie in a pocket opening"
    return None


def parse_call(call):
    """'safety' or 'BALL:POCKET' -> 'safety' / (ball, pocket); None if malformed."""
    if not isinstance(call, str):
        return None
    c = call.strip().lower()
    if c == "safety":
        return "safety"
    if ":" not in c:
        return None
    ball, pocket = (x.strip() for x in c.split(":", 1))
    if ball not in OBJ_IDS or pocket not in POCKET_IDS:
        return None
    return ball, pocket


# ----------------------------------------------------------------------------- the game
class Game:
    """One rack between players 0 and 1. `breaker` breaks with ball in hand above the head string."""

    def __init__(self, seed: int, breaker: int, keep_systems: bool = False):
        self.seed, self.breaker = int(seed), int(breaker)
        self.pos = rack(self.seed)
        self.group = {0: None, 1: None}           # "solids" / "stripes" once assigned
        self.turn = self.breaker
        self.ball_in_hand = "kitchen"             # None, "kitchen" (above the head string: the break, a break scratch)
                                                  # or "anywhere" (after any other foul)
        self.break_done = False
        self.k = 0
        self.n_shots = {0: 0, 1: 0}
        self.voids = {0: 0, 1: 0}                      # D10: each player's void shots
        self.shots: list[dict] = []
        self.decisions: list[dict] = []
        self.done = False
        self.winner = None                        # 0 / 1, None for a draw (or not over)
        self.result = None                        # why it ended
        self.keep_systems = keep_systems
        self.systems: list = []
        self.execute = None                       # the stroke: f(p, pos, dec) -> the cue at contact (plugin.py: the
                                                  # G1 in MuJoCo); None: the request exactly (billiards' cue machine)

    def placement(self, dec: dict):
        """Where the cue ball goes with ball in hand: the requested spot, else where it lies if that is allowed, else
        the default spot (above the head string or the head spot); None without ball in hand."""
        if not self.ball_in_hand:
            return None
        others = {k: v for k, v in self.pos.items() if k != "cue"}
        if dec.get("cue_xy") is not None:
            return tuple(dec["cue_xy"])
        if "cue" in self.pos and placement_error(others, self.pos["cue"], self.ball_in_hand == "kitchen") is None:
            return self.pos["cue"]
        return kitchen_spot(others) if self.ball_in_hand == "kitchen" else free_spot(others, *HEAD_SPOT)

    def table_for(self, dec: dict) -> dict:
        """The balls as the stroke of this decision finds them (the cue ball placed first with ball in hand)."""
        placed = self.placement(dec)
        if placed is None:
            return dict(self.pos)
        return dict({k: v for k, v in self.pos.items() if k != "cue"}, cue=(float(placed[0]), float(placed[1])))

    def stroke(self, p: int, dec: dict) -> dict:
        """The cue's state where its tip meets the cue ball: {contact, V0, phi, theta, a, b, ...} (pooltool's units),
        or contact False with why (touched, fell, no contact in time). Measured by `execute`; the shot's execution
        scatter (EXEC_SIGMA) is drawn on top of it in shoot()."""
        if dec.get("late_s") is not None:                  # D22: past the shot clock, the stroke is not played
            return {"contact": False, "late_s": float(dec["late_s"])}
        if self.execute is None:
            return {"contact": True, "V0": float(dec["speed"]), "phi": float(dec["aim_deg"]), "theta": 0.0,
                    "a": float(dec["spin_x"]), "b": float(dec["spin_y"])}
        return self.execute(p, dict(self.pos), dec)

    # --- what a player may hit
    def objects_left(self) -> list[str]:
        return [b for b in OBJ_IDS if b in self.pos]

    def left_in_group(self, p: int) -> list[str]:
        g = self.group[p]
        return [] if g is None else [b for b in GROUPS[g] if b in self.pos]

    def on_eight(self, p: int) -> bool:
        return self.group[p] is not None and not self.left_in_group(p)

    def a_group_cleared(self) -> bool:
        return any(all(b not in self.pos for b in GROUPS[g]) for g in GROUPS)

    def targets(self, p: int) -> list[str]:
        """The balls p may hit first (and call). WPA 4.4: on an open table any object ball but the 8, unless a group
        has been completely pocketed: then the shooter may claim it and shoot the 8."""
        if not self.break_done or self.group[p] is None:
            balls = [b for b in self.objects_left() if b != "8"]
            if self.break_done and self.a_group_cleared() and "8" in self.pos:
                balls.append("8")
            return balls
        return ["8"] if self.on_eight(p) else self.left_in_group(p)

    def group_name(self, p: int) -> str:
        if self.group[p] is None:
            return "open" + (" (a group is cleared: you may shoot the 8)" if self.break_done and self.a_group_cleared() else "")
        return self.group[p] + (" (on the 8)" if self.on_eight(p) else "")

    def must_call(self, p: int) -> bool:
        """Every shot after the break is called (a ball and a pocket, or safety)."""
        return self.break_done

    def on_the_8(self, p: int) -> bool:
        """p may legally shoot the 8 now (its group cleared, or WPA 4.4's claim on an open table)."""
        return self.break_done and "8" in self.targets(p)

    # --- a shot
    def check(self, p: int, dec: dict) -> str | None:
        """Why the decision is not allowed now (None: fine). Never changes the state."""
        if self.done or p != self.turn:
            return "it is not your turn"
        has_cue = dec.get("cue_xy") is not None
        if has_cue and self.ball_in_hand is None:
            return "you do not have ball in hand: leave out cue_x / cue_y"
        if has_cue:
            e = placement_error({k: v for k, v in self.pos.items() if k != "cue"}, dec["cue_xy"],
                                self.ball_in_hand == "kitchen")
            if e:
                return e
        call = dec.get("call")
        if not self.break_done:
            if call is not None:
                return "the break is not called: leave out call"
            return None
        if call is None:
            return ("every shot after the break is called: call=BALL:POCKET (pockets "
                    f"{', '.join(POCKET_IDS)}) or call=safety")
        c = parse_call(call)
        if c is None:
            return f"call must be BALL:POCKET (a ball number and one of {', '.join(POCKET_IDS)}) or safety"
        if c != "safety":
            ball, pocket = c
            if ball not in self.pos or ball == "cue":
                return f"ball {ball} is not on the table"
            if ball not in self.targets(p):
                return (f"you may not call ball {ball}: call one of your balls "
                        f"({', '.join(self.targets(p))})" + (" or safety" if ball != "8" else ""))
        return None

    def shoot(self, p: int, dec: dict) -> dict:
        err = self.check(p, dec)
        assert err is None, err
        snap = copy.deepcopy({k: v for k, v in self.__dict__.items() if k != "execute"})
        self.decisions.append(dict(logged(dec), player=p))
        self.n_shots[p] += 1
        placed = self.placement(dec)
        if placed is not None:
            self.pos = self.table_for(dec)
        was_break = not self.break_done
        targets = self.targets(p)
        on8 = self.on_the_8(p)
        call = None if was_break else parse_call(dec["call"])
        called = None if call in (None, "safety") else call          # (ball, pocket)
        if placed is not None and "view" in dec:              # a peer placed the cue ball itself: it knows where
            dec = dict(dec, view=dict(dec["view"], cue=(float(placed[0]), float(placed[1]))))
        st = self.stroke(p, dec)
        pos0 = dict(self.pos)
        from_kitchen = self.ball_in_hand == "kitchen" and not was_break     # WPA 3.11 (the break has no such rule)
        stroke_foul = stroke_fault(st)
        retry, miscue = None, False
        if stroke_foul:
            s, out = None, still(self.pos)
        else:
            dphi, dv, da, db = scatter(self.seed, self.k)                    # the scatter at contact (EXEC_SIGMA)
            miscue = math.hypot(st["a"], st["b"]) > SPIN_MAX                 # D13: clipped to the miscue limit
            ap = (st["phi"] + dphi) % 360.0
            aV = float(np.clip(st["V0"] * (1.0 + dv), 0.01, TABLE_V_MAX))
            aa, ab = st["a"] + da, st["b"] + db
            th = float(st["theta"])
            r = math.hypot(aa, ab)
            if r > SPIN_MAX:
                aa, ab = aa * SPIN_MAX / r, ab * SPIN_MAX / r
            s, out, retry = simulate_guarded(self.pos, ap, aV, float(aa), float(ab), th,
                                             continuous=self.keep_systems, head_check=from_kitchen)
            if s is None and self.voids[p] < MAX_VOID_SHOTS:
                self.__dict__.update(snap)
                return self.void_shot(p, dec, f"the physics engine could not resolve the shot: {out}")
            if s is None:                                                # D10: no void shots left
                stroke_foul = (f"engine: the physics engine could not resolve the shot and your {MAX_VOID_SHOTS} void "
                               "shots are used (D10)")
                out = still(self.pos)
        if self.keep_systems:
            self.systems.append((self.k, p, pos0, s))
        off = [x for x in out["pocketed"] if x != "cue" and out["pocket_of"][x] == "off_table"]
        potted = [x for x in out["pocketed"] if x != "cue" and x not in off]
        scratch = "cue" in out["pocketed"]
        # --- fouls (WPA 3.1-3.3, 3.5, 3.11; the break 4.3)
        foul = stroke_foul
        illegal_break = was_break and not stroke_foul and not potted and len(out["object_balls_to_cushion"]) < 4
        if foul:
            pass
        elif scratch:
            foul = "cue ball pocketed"
        elif off:
            foul = "object ball driven off the table"
        elif was_break:
            if illegal_break:
                foul = "illegal break: no ball potted and fewer than 4 object balls reached a cushion"
        elif out["first_hit"] is None:
            foul = "no ball hit"
        elif out["first_hit"] not in targets:
            foul = f"the first ball hit ({out['first_hit']}) is not one of yours"
        elif from_kitchen and pos0[out["first_hit"]][1] < HEAD_STRING_Y and not out["crossed_head_string"]:
            foul = ("bad play from above the head string: the first ball hit lay above the head string and the cue "
                    "ball had not crossed the head string before that contact")
        elif not potted and not out["cushion_after_first"]:
            foul = "no ball reached a cushion after the first contact and none was potted"
        newpos = dict(out["positions"])
        result, winner = None, None
        respotted_8 = False
        if was_break and ("8" in potted or "8" in off):    # 4.3(e)-(g): the 8 on the break is spotted, play goes on
            newpos["8"] = spot_ball({k: v for k, v in newpos.items() if k != "8"})
            potted = [x for x in potted if x != "8"]; off = [x for x in off if x != "8"]; respotted_8 = True
        if "8" in off:                                     # 4.8(d)
            winner, result = 1 - p, "8 driven off the table"
        elif "8" in potted:
            if foul or not on8:
                winner, result = 1 - p, ("8 potted on a foul" if foul else "8 potted before clearing the group")
            elif called is None or called[0] != "8" or out["pocket_of"]["8"] != called[1]:
                winner, result = 1 - p, "8 potted in a pocket that was not called"
            else:
                winner, result = p, "8 potted legally in the called pocket"
        # the call is made iff the called ball went legally into the called pocket (WPA 4.5, 4.6)
        made = bool(called and not foul and out["pocket_of"].get(called[0]) == called[1])
        assigned = None
        if result is None and made and self.group[p] is None and called[0] != "8":   # open table: WPA 4.4
            g = "solids" if called[0] in SOLIDS else "stripes"
            self.group[p], self.group[1 - p] = g, OTHER_GROUP[g]
            assigned = g
        self.pos = newpos
        if result is not None:
            self.done, self.winner, self.result = True, winner, result
            keep = False
        else:
            # 4.3(c): a ball pocketed on a legal break (the 8 included, spotted again) keeps the breaker at the table
            keep = (not foul and (bool(potted) or respotted_8)) if was_break else made
        if not self.done:
            if was_break and illegal_break and not scratch:
                # D2, 4.3(d)(1): after an illegal break the incoming player takes the table as it lies
                self.ball_in_hand = None
            elif foul:
                # 4.3(g)(2)/(h)(2): a foul on the break: ball in hand above the head string; 4.9: otherwise anywhere
                self.ball_in_hand = "kitchen" if was_break else "anywhere"
                if scratch:
                    self.pos.pop("cue", None)
            else:
                self.ball_in_hand = None
            self.turn = p if keep else 1 - p
        self.break_done = True
        rec = {"k": self.k, "player": p, "break": was_break, "requested": logged(dec),
               "stroke": stroke_record(st, miscue),
               "cue_placed_at": None if placed is None else [round(placed[0], 4), round(placed[1], 4)],
               "first_hit": out["first_hit"], "potted": potted + (["8"] if respotted_8 else []),
               "pockets": {x: out["pocket_of"][x] for x in out["pocketed"] if x != "cue"},
               "cue_ball_pocketed": scratch, "off_table": off, "foul": foul, "eight_respotted": respotted_8,
               "call": None if was_break else ("safety" if call == "safety" else f"{called[0]}:{called[1]}"),
               "call_made": made, "group_assigned": assigned, "keeps_turn": bool(keep) and not self.done,
               "object_balls_to_cushion": len(out["object_balls_to_cushion"]),
               "game_over": self.done, "result": result}
        if retry:
            rec["physics_retry"] = retry
        self.shots.append(rec)
        self.k += 1
        if not self.done:
            self._check_cap()
        return rec

    def void_shot(self, p: int, dec: dict, why: str) -> dict:
        """Deviation D10: a shot the physics engine cannot resolve even with the aim nudged (plugin.guard_engine) is
        void: nothing moves (a requested cue placement is undone too), no foul, the same player shoots again with
        the same ball in hand. The shot number advances (the next attempt gets a new execution draw, so the same
        command is not the same shot), the player's shot count does not; a player has MAX_VOID_SHOTS of these (shoot:
        the next one is a counted foul). Deterministic: the replay voids it too."""
        err = self.check(p, dec)
        assert err is None, err
        self.voids[p] += 1
        self.decisions.append(dict(logged(dec), player=p, void=True))
        c = None if not self.break_done else parse_call(dec.get("call"))
        rec = {"k": self.k, "player": p, "break": not self.break_done, "void": why,
               "requested": logged(dec), "stroke": None,
               "cue_placed_at": None, "first_hit": None, "potted": [], "pockets": {}, "cue_ball_pocketed": False,
               "off_table": [], "foul": None, "eight_respotted": False,
               "call": None if c is None else ("safety" if c == "safety" else f"{c[0]}:{c[1]}"), "call_made": False,
               "group_assigned": None, "keeps_turn": True, "object_balls_to_cushion": 0, "game_over": False,
               "result": None}
        self.shots.append(rec)
        self.k += 1
        return rec

    def _check_cap(self) -> None:
        if all(self.n_shots[q] >= MAX_SHOTS for q in (0, 1)):
            left = {q: (len(self.left_in_group(q)) if self.group[q] else 7) for q in (0, 1)}
            self.done = True
            self.winner = None if left[0] == left[1] else (0 if left[0] < left[1] else 1)
            self.result = f"shot limit: balls left in own group {left[0]} - {left[1]}"
            # a tie at the cap (winner None) is decided by the chess clocks: the service calls resolve_tiebreak()
        elif self.n_shots[self.turn] >= MAX_SHOTS:          # out of shots: the turn passes (ball in hand stays)
            self.turn = 1 - self.turn

    def resolve_tiebreak(self, winner: int, clock_left_s) -> None:
        """The last-resort rule for a tie at the shot limit: the player with more chess-clock time left wins (the
        service supplies the clocks; they are recorded in the trajectory and applied again on replay)."""
        assert self.done and self.winner is None
        self.winner = int(winner)
        self.tiebreak = {"winner": int(winner), "clock_left_s": [float(c) for c in clock_left_s]}
        self.result += f"; tie broken by chess-clock time left ({clock_left_s[0]:.1f} s - {clock_left_s[1]:.1f} s)"

    def state_sha(self) -> str:
        h = hashlib.sha256()
        for k in sorted(self.pos):
            h.update(k.encode()); h.update(np.array(self.pos[k], dtype=np.float64).tobytes())
        h.update(repr((self.group[0], self.group[1], self.turn, self.ball_in_hand, self.break_done, self.k,
                       self.n_shots[0], self.n_shots[1], self.done, self.winner, self.result)).encode())
        return h.hexdigest()


# ----------------------------------------------------------------------------- shot planning (geometry only)
def stroke_fault(st: dict) -> str | None:
    """The foul of a stroke that ended before its tip met the cue ball (None: it met it). WPA 3.6: a ball touched by
    the robot, its cue or its bridge (the touched ball stays where it was: the stroke stage does not move it);
    WPA 3.14: no contact within the stroke's time, also when the robot fell; D22: the shot came after the shot clock
    (SHOT_CLOCK_S of the shooter's own chess clock since its previous shot; not played); D21: a stroke that met
    it with one hand (the cue not lying in the bridge's V at contact, or the bridge not bearing on the table: it floated)
    is a foul too, the balls left as they lay."""
    if st.get("late_s") is not None:
        return (f"shot time: the shot came {st['late_s']:g} s of your clock after your previous one, at most "
                f"{SHOT_CLOCK_S:g} (D22)")
    if st.get("touched"):
        t = st["touched"][0]
        return f"touched ball: the {t['by']} touched ball {t['ball']} (WPA 3.6)"
    if not st.get("contact"):
        why = "the robot fell" if st.get("fell") else "the cue tip did not reach the cue ball in time"
        return f"shot clock: {why} (WPA 3.14)"
    if "in_groove" in st and not st["in_groove"]:
        return "no bridge: the cue did not lie in the bridge at contact (one-hand stroke, D21)"
    if "bridge_load_n" in st and st["bridge_load_n"] < BRIDGE_LOAD_MIN_N:
        return (f"no bridge: the bridge did not bear on the table at contact ({st['bridge_load_n']:g} N, at least "
                f"{BRIDGE_LOAD_MIN_N:g}; D21)")
    return None


def stroke_record(st: dict, miscue: bool) -> dict:
    """What the shot record keeps of the stroke: the measured cue at contact (before the scatter) and how it went;
    loose_s (when the cue came to lie in the bridge, None: never), in_groove and bridge_load_n (D21: the cue in the
    bridge's V and the bridge's load on the table at contact)."""
    keys = ("bridge", "stance", "contact", "t_contact_s", "V0", "phi", "theta", "a", "b", "v_lateral", "fell",
            "loose_s", "in_groove", "bridge_load_n", "late_s")
    out = {k: (round(st[k], 4) if isinstance(st[k], float) else st[k]) for k in keys if k in st}
    if st.get("touched"):
        out["touched"] = st["touched"][:3]
    if miscue:
        out["miscue"] = True
    return out


# ----------------------------------------------------------------------------- single player: the match
def _opponent():
    """The scripted opponent (eightball_opponent.py: levels 1-3, their planner and level 3's trials; private, sport.toml
    [package] private_official): imported only where a match with a level needs it, never in the practice sandbox."""
    import eightball_opponent  # noqa: PLC0415
    return eightball_opponent


class Match:
    """The player (0) against the scripted opponent (1) of a level: one rack. Lock-step: after the player's shot (and
    review) the opponent plays its turn in `follow()`. If the opponent breaks, it does so at construction."""

    def __init__(self, level: int, seed: int, breaker: int = 0, keep_systems: bool = False):
        self.level, self.seed = int(level), int(seed)
        self.read = [] if _opponent().LEVELS[self.level].get("privileged") else None    # level 3's reading: the player's aim errors
        self.g = Game(self.seed, int(breaker), keep_systems=keep_systems)
        self.opening = self.follow()

    playable = None   # billiards_g1-3: f(p, table, decision) -> why the platform cannot stroke it (None: it can)

    def follow(self) -> list[dict]:
        recs = []
        while not self.g.done and self.g.turn == 1:
            recs.append(self.g.shoot(1, self.turn_decision()))       # a void shot: a new draw next time (k advanced)
        return recs

    def turn_decision(self) -> dict:
        """The opponent's decision for its next shot: on the table it sees (view_of), with this shot's draws (a
        platform seat's program decides the same way in its own process: plugin.py SeatMatch)."""
        return self.decide(_opponent().view_of(self.g, self.level), np.random.default_rng([self.seed, 104729, self.g.k]))

    def decide(self, view, rng) -> dict:
        """The opponent's decision on the table it sees (view). billiards_g1-3, the peer levels: when the platform cannot
        stroke it (self.playable says why), the opponent decides again on the same table without that stroke (REFUSED:
        reachable() rules out the strokes near it, so the planner and level 1's simple safety take their next one),
        at most REDECIDE times; then it plays the last decision (a shot-clock foul). The privileged level tries
        its strokes itself (trial_decision). Deterministic: the same rng draws, the same platform plans."""
        O = _opponent()
        privileged = O.LEVELS[self.level].get("privileged")
        O.REFUSED.clear()
        try:
            for i in range(O.REDECIDE + 1):
                d = O.opponent_decision(view, 1, self.level, rng, self.read)
                if view is not self.g:                       # a peer: its stroke is planned on the table it sees,
                    d = self.legal(dict(d, view=dict(view.pos)))   # a placement or call its eyes got wrong: legal
                elif privileged:
                    d = dict(d, rehearse=O.LEVELS[self.level].get("rehearse", True))   # (plugin.execute)
                if privileged or self.playable is None or i == O.REDECIDE:
                    return d
                seen = dict(d["view"]) if "view" in d else self.g.table_for(d)
                placed = self.g.placement(d)
                if placed is not None:                       # (as Game.shoot sees it)
                    seen["cue"] = (float(placed[0]), float(placed[1]))
                if "cue" not in seen or self.playable(1, seen, d) is None:
                    return d
                O.REFUSED.append((seen["cue"], float(d["aim_deg"])))
        finally:
            O.REFUSED.clear()

    def legal(self, d: dict) -> dict:
        """A peer's decision made legal on the true table: a placement that touches a ball (perception error) gives
        way to the default placement, then a call of a ball it may not call to safety."""
        if self.g.check(1, d) and "cue_xy" in d:
            d = {k: v for k, v in d.items() if k != "cue_xy"}
        if self.g.check(1, d) and d.get("call") not in (None, "safety"):
            d = dict(d, call="safety")
        return d

    def shot(self, dec: dict) -> dict:
        """The player's shot; the privileged level then reads it (read_error, on the table the stroke found)."""
        table = self.g.table_for(dec)
        rec = self.g.shoot(0, dec)
        if self.read is not None:
            e = _opponent().read_error(table, rec)
            if e is not None:
                self.read.append(e)
        return rec

    def state_sha(self) -> str:
        return self.g.state_sha()
