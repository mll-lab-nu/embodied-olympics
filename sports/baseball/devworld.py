"""baseball's practice world (the practice service's and the practice sandbox's hooks, core/practice.py; sport.toml
[devworld]): the match's world (world.py, referee.py, rules.py: the same robots, physics, umpire and cameras) with
two sides and no scripted team, at the world seed 1 000 000 + S.

  opponents   none     the other side's robots are placed as at every pitch and stand there: nobody commands them
                       (its batter never swings, its fielders never move); while you bat, the pitching machine
                       pitches from the rubber in its pitcher's place (below)
              self     format duel: both sides yours (acts {A: [...], B: [...]})
              practice_player  the practice player on the other side (sport.toml [devworld.practice_player]: a program of its own in
                       its own container; synchronous worlds only)
              An official opponent (the scripted team, any level) is never offered.
  you         your task's seat (format single: side A); scene {first: you | opponent} (self: A | B): who bats first
              (the visitors), default you (self: A)
  /set        between pitches (the stage `ready`): {situation?, pitch?}
              situation  {batting: you | opponent, inning: 1-2, outs: 0-2, balls: 0-3, strikes: 0-2,
                         bases: [first, second, third] (each true / false: a runner of the batting side there),
                         batter: b1-b5}: the game moved there, every robot placed again for a new pitch (the pitch
                         timer restarts; runs and hits unchanged; omitted fields keep their value)
              pitch      the pitching machine (opponent none, while you bat): {speed: 8-14 m/s (default 9), y: -0.6
                         to 0.6 m and z: 0.1-1.2 m (where it crosses the plate's middle plane, x = 0.2155; default
                         0, 0.53: the zone's middle), delay_s: 0.5-12 (after the placing, default 2), scatter: true |
                         false | a sigma in degrees (0-5; true: 1.5, the direction noise of D9's release timing on a
                         pitcher's arm, an estimate; default none)}, each number a value or [lo, hi] drawn per pitch
                         from the world's own stream; every following pitch until changed; {pitch: {off: true}}
                         stops it (the pitch timer then calls balls); reply {ok, machine}
  /truth      the ball (position, velocity, spin, who holds it), every robot on the field (both sides: pose,
              joints, fallen), the game (the rules engine's state), the stage, the umpire's record of this pitch
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

import ball as BL
import field as F
import robots as R
from core.sport import Refused
from world import DT, SUB

SEED0 = 1_000_000
PP = "practice_player"                            # the framework's practice player name (framework/task/practice.py)
OPPONENTS = ("none", "self", PP)
MACHINE = {"speed": (9.0, 9.0), "y": (0.0, 0.0), "z": (0.53, 0.53), "delay_s": (2.0, 2.0)}
BOUNDS = {"speed": (8.0, 14.0), "y": (-0.6, 0.6), "z": (0.1, 1.2), "delay_s": (0.5, 12.0)}
SCATTER_DEG = 1.5                                 # deg: the machine's direction noise (pitch.scatter true): the
                                                  # sigma of its elevation and heading, each; D9's 1.5 ms release-
                                                  # timing scatter on an arm turning about 17 rad/s (an estimate)
RELEASE = (0.35, -0.25, 1.45)                     # the machine's release point from the pitcher's pelvis (forward,
                                                  # left, up: an overhand release in front of its right shoulder,
                                                  # clear of its own glove at the set position)
SITUATION = ("batting", "inning", "outs", "balls", "strikes", "bases", "batter")


# ================================================================================================ the world's config
def config(cfg, seat: str, opponent: str, seed: int, scene: dict | None):
    """The practice world's MatchConfig from the task's (core.serve.config_from_env in the practice container): the
    duel's two sides, no scripted team, whatever the task's format."""
    try:
        S = int(seed)
    except (TypeError, ValueError):
        raise Refused("seed must be an integer in [0, 1000000)")
    if not 0 <= S < SEED0:
        raise Refused("seed must be an integer in [0, 1000000)")
    duel = len(cfg.seats) > 1
    if opponent not in OPPONENTS or (opponent == "self" and not duel):
        offered = [x for x in OPPONENTS if duel or x != "self"]
        raise Refused(f"opponent must be one of {offered} (the scripted team, any level, is never offered)")
    scene = dict(scene or {})
    if set(scene) - {"first"}:
        raise Refused("scene: only {first: you | opponent} (opponent self: A | B)")
    me = seat if duel and seat in ("A", "B") else "A"
    other = "B" if me == "A" else "A"
    first = scene.get("first", "A" if opponent == "self" else "you")
    first = {"you": me, "opponent": other}.get(first, first) if opponent != "self" else first
    if first not in ("A", "B"):
        raise Refused("scene.first must be you or opponent (opponent self: A or B)")
    params = {k: v for k, v in (cfg.params or {}).items() if k != "practice"}
    return dataclasses.replace(cfg, format="duel", seats=("A", "B"), sides=None, seed=SEED0 + S, first=first,
                               level=None, robots=None, platform=None,
                               params={**params, "practice": {"opponent": opponent, "seat": me, "other": other}})


def seats(cfg_p, seat) -> tuple[str, ...]:
    """The seats the practising seat controls in its practice world."""
    pr = (cfg_p.params or {}).get("practice") or {}
    return ("A", "B") if pr.get("opponent") == "self" else (pr.get("seat", "A"),)


def practice(m) -> dict:
    return (m.cfg.params or {}).get("practice") or {}


# ================================================================================================ /set
def set_(m, seat, body: dict) -> dict:
    body = dict(body or {})
    body.pop("id", None)
    bad = sorted(set(body) - {"situation", "pitch"})
    if bad or not body:
        raise Refused(f"/set takes situation and / or pitch (unknown: {bad}); GET / for the fields")
    if m.stage != "ready" or m.ump is None or m.ump.released is not None:
        raise Refused("/set between pitches only (the stage ready, before the release): step until the next placing",
                      409)
    out = {"ok": True}
    if "pitch" in body:
        out["machine"] = machine(m).configure(body["pitch"])
    if "situation" in body:
        out["situation"] = situation(m, seat, body["situation"])
    return out


def _int(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise Refused(f"situation.{what}: an integer {lo}-{hi}")
    return v


def situation(m, seat, s) -> dict:
    """The game moved to the situation s (module docstring), the robots placed again for a new pitch."""
    import rules
    from match import LINEUP
    if not isinstance(s, dict) or set(s) - set(SITUATION):
        raise Refused(f"situation: an object of {list(SITUATION)}")
    g = m.game
    side = m.side_of_seat(seat)
    if "batting" in s:
        if s["batting"] not in ("you", "opponent"):
            raise Refused("situation.batting: you or opponent")
        want = side if s["batting"] == "you" else m.other(side)
        bat = "A" if m.name["A"] == want else "B"           # the rules' side that is to bat
        if g.batting() != bat:
            g.top = not g.top
            g.half_runs = 0
            g.on_field, g.play = [], g._new_play()
            g.batter = None
    if "inning" in s:
        g.inning = _int(s["inning"], 1, g.innings, "inning")
    for k, hi in (("outs", 2), ("balls", 3), ("strikes", 2)):
        if k in s:
            setattr(g, k, _int(s[k], 0, hi, k))
    if "batter" in s:
        if s["batter"] not in LINEUP:
            raise Refused(f"situation.batter: one of {list(LINEUP)}")
        g.order[g.batting()] = LINEUP.index(s["batter"])
    if "bases" in s:
        b = s["bases"]
        if not isinstance(b, list) or len(b) != 3 or any(not isinstance(x, bool) for x in b):
            raise Refused("situation.bases: [first, second, third], each true or false")
        g.on_field, g.play = [], g._new_play()
        g.batter = None
        due = g.order[g.batting()]
        free = [(due + j) % rules.LINEUP for j in range(1, rules.LINEUP)]   # the batter is the one due
        for base in (3, 2, 1):
            if b[base - 1]:
                g.on_field.append(g._new_runner(free.pop(0), base))
    if g.batter is None or "batter" in s:
        g.batter = None
        g.batter = g.next_batter()
    g.phase = rules.PITCH
    m.slots = {rid: sl for rid, sl in m.slots.items() if rid in {r["rid"] for r in g.on_field}}
    m.review = m.half_over = False
    m.reset()
    v = m.game_view(side)
    return {k: v[k] for k in ("inning", "half", "batting", "outs", "balls", "strikes", "bases", "batter")}


# ================================================================================================ the pitching machine
class Machine:
    """The pitching machine of a practice world with opponent none: while the practising seat bats, it pitches each
    pitch from its (idle) pitcher's place: the ball let go of the pitcher's hand at RELEASE and sent to cross the
    plate's middle plane at (y, z) at `speed` (gravity, drag: ball.fly_to_x), delay_s after the placing; the umpire
    judges it as any pitch (the release is the pitcher's)."""

    def __init__(self, m):
        self.m, self.on = m, True
        self.r = dict(MACHINE)
        self.scatter = 0.0                            # deg: the direction noise's sigma (0: none)
        self.rng = np.random.default_rng([int(m.cfg.seed), 7319])
        self.draw = None                              # this pitch's values (drawn at its placing)
        self.unit = None
        self.pitches = 0

    def configure(self, p) -> dict:
        if p is None or (isinstance(p, dict) and p.get("off") is True and len(p) == 1):
            self.on = False
            return self.describe()
        if not isinstance(p, dict) or set(p) - {*BOUNDS, "scatter", "off"}:
            raise Refused(f"pitch: an object of {sorted([*BOUNDS, 'scatter', 'off'])}")
        r = dict(self.r)
        for k, (lo, hi) in BOUNDS.items():
            if k not in p:
                continue
            v = p[k]
            v = [v, v] if isinstance(v, (int, float)) and not isinstance(v, bool) else v
            if not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                                and math.isfinite(x) for x in v)):
                raise Refused(f"pitch.{k}: a number or [lo, hi]")
            if not lo <= v[0] <= v[1] <= hi:
                raise Refused(f"pitch.{k}: within [{lo}, {hi}], lo <= hi")
            r[k] = (float(v[0]), float(v[1]))
        sc = p.get("scatter", None)
        if sc is not None and not (isinstance(sc, bool) or (isinstance(sc, (int, float)) and 0 <= sc <= 5)):
            raise Refused("pitch.scatter: true, false or its sigma in degrees (0-5)")
        self.r, self.on = r, p.get("off") is not True
        if sc is not None:
            self.scatter = SCATTER_DEG if sc is True else float(sc or 0.0)
        self.draw = None
        return self.describe()

    def describe(self) -> dict:
        return {"on": self.on, **{k: list(v) for k, v in self.r.items()}, "scatter": self.scatter,
                "pitches": self.pitches}

    def active(self) -> bool:
        """Does the machine pitch now: opponent none, the practising seat's side bats."""
        m, pr = self.m, practice(self.m)
        return self.on and pr.get("opponent") == "none" and m.batting() == m.side_of_seat(pr.get("seat", "A"))

    def after_step(self, events: list) -> None:
        """After the world's control step: at this pitch's time, the ball let go and sent (a release event)."""
        m = self.m
        if m.stage != "ready" or m.ump is None or m.ump.released is not None or not self.active():
            return
        if self.unit != m.n_unit:
            self.unit = m.n_unit
            self.draw = {k: float(self.rng.uniform(lo, hi)) for k, (lo, hi) in self.r.items()}
        W = m.W
        if (m.k + 1 - m.ump.k0) * DT < self.draw["delay_s"] or W.hands.holder != (R.PITCHER, "hand"):
            return
        x, y = W.team.pos(R.PITCHER)
        yaw = W.team.heading(R.PITCHER)
        c, s = math.cos(yaw), math.sin(yaw)
        fwd, left, up = RELEASE
        p0 = np.array([x + fwd * c - left * s, y + fwd * s + left * c, up])
        v = aim(p0, self.draw["speed"], self.draw["y"], self.draw["z"])
        if self.scatter:                              # the machine's own direction noise, from the fielding side's
            err = m.scatter[m.fielding()].normal(size=2)   # stream as a pitcher's release scatter (D9)
            v = turned(v, *(math.radians(self.scatter) * err))
        n = W.step_n
        W.put_ball(p0, v)                             # the pitcher's hand lets go (every hold reset)
        W.hands.excluded[R.PITCHER] = n + round(0.5 / (DT / SUB))
        W.hands.released = (R.PITCHER, n, v.copy())
        events.append({"ev": "release", "robot": R.PITCHER, "side": "hand", "how": "machine", "n": n,
                       "speed": round(float(np.linalg.norm(v)), 3)})
        self.pitches += 1


def turned(v, d_el: float, d_az: float) -> np.ndarray:
    """v with its elevation and heading moved by d_el and d_az (rad), its speed kept."""
    sp = float(np.linalg.norm(v))
    el = math.asin(max(-1.0, min(1.0, v[2] / sp))) + d_el
    az = math.atan2(v[1], v[0]) + d_az
    return sp * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def cross(p0, v, h: float = 0.002) -> np.ndarray:
    """Where a flight (gravity, drag: ball.aero without spin) from p0 at v crosses x = ZONE_X: (y, z), the ground
    ignored (z may come out below it: aim's measure for a pitch that would land first)."""
    p, v = np.array(p0, float), np.array(v, float)
    g = np.array([0.0, 0.0, -9.81])
    for _ in range(int(3.0 / h)):
        a = g + BL.aero(v, np.zeros(3))[0] / BL.MASS
        p1, v = p + h * v + 0.5 * h * h * a, v + h * a
        if p1[0] <= F.ZONE_X:
            f = (p[0] - F.ZONE_X) / (p[0] - p1[0])
            return (p + f * (p1 - p))[1:]
        p = p1
    return p[1:]


def aim(p0, speed: float, y: float, z: float) -> np.ndarray:
    """The velocity of `speed` from p0 whose flight (gravity, drag) crosses x = ZONE_X at (y, z) (Newton steps on
    elevation and heading from the drag-free aim)."""
    d = np.array([F.ZONE_X, y, z]) - p0
    flat = math.hypot(d[0], d[1])
    el, az = math.atan2(d[2], flat), math.atan2(d[1], d[0])
    for _ in range(6):                                # the drag-free aim (the low arc) as the start
        t = flat / (speed * math.cos(el))
        el = math.atan2(d[2] + 0.5 * 9.81 * t * t, flat)

    def vel(e, a):
        return speed * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])

    for _ in range(20):
        f = cross(p0, vel(el, az)) - (y, z)
        if abs(f).max() < 5e-4:
            break
        h = 1e-4
        J = np.column_stack([(cross(p0, vel(el + h, az)) - (y, z) - f) / h,
                             (cross(p0, vel(el, az + h)) - (y, z) - f) / h])
        try:
            de, da = np.linalg.solve(J, -f)
        except np.linalg.LinAlgError:
            break
        el, az = el + float(np.clip(de, -0.2, 0.2)), az + float(np.clip(da, -0.2, 0.2))
    return vel(el, az)


def machine(m) -> Machine:
    """The world's pitching machine, its step hook installed on first use (the world's own step, then the machine)."""
    mc = getattr(m, "_machine", None)
    if mc is None:
        mc = m._machine = Machine(m)
        step = m.W.step

        def stepped(probe=None):
            events = step(probe)
            mc.after_step(events)
            return events
        m.W.step = stepped
    return mc


def install(m) -> None:
    """A practice world with opponent none gets its pitching machine at once (on by default)."""
    if practice(m).get("opponent") == "none":
        machine(m)


# ================================================================================================ /truth
def truth(m, seat) -> dict:
    """Package 1 (practice only, never in a match): the practice world's ground truth."""
    W = m.W
    robots = {}
    for side in m.sides:
        for ent, i in m.on_field(side).items():
            st = W.robot_state(i)
            robots.setdefault(side, {})[ent] = {k: st[k] for k in ("x", "y", "z", "yaw", "joints", "fallen", "holding")}
    h = W.hands.holder
    holder = None
    if h is not None:
        side = m.fielding() if h[0] in R.DEFENCE else m.batting()
        holder = {"side": side, "entity": m.entity_of(h[0]), "in": h[1]}
    return {"t_sim": round(m.k * DT, 3), "k": int(m.k), "stage": m.stage,
            "ball": {"pos": W.ball_pos().tolist(), "vel": W.ball_vel().tolist(), "spin": W.ball_spin().tolist(),
                     "held_by": holder},
            "robots": robots, "game": m.game.state(log=False),
            "pitch": dict(m.ump.info) if m.ump is not None else None,
            "machine": m._machine.describe() if getattr(m, "_machine", None) is not None else None}
