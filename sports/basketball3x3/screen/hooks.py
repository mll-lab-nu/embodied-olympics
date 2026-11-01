"""Basketball 3x3: the screening hooks (tools/screen/README.md; docs/construction_zh.md step 4;
docs/screening/basketball3x3.md §6). Not part of the simulator (tools/sportlib.py leaves sports/<sport>/screen/ out).

The format is the team format (six seats, no scripted opponent): every variant plays team A against the unchanged
reference (team B) on the same seeds with both first possessions (batch.py --format team --opp-variant reference
--firsts A,B). Every player is the reference (builtin_players.Reference) reading the ball's true position instead of
its camera (sport.toml declares no perception noise; the camera reference is the variant "camera"), with exactly one
part changed:

  reference   the reference, the ball's true position every call
  camera      the reference unchanged (head camera, images rendered): the match the players see
  rep1, rep2  replicas that change nothing that matters: +0.001 on a walking command's forward (rep1) or turning (rep2)
              speed (the noise floor of a chaotic simulation)

simple baselines (whole teams; they keep the reference's check-ball handling and hand swap)
  stand       builtin_players.Stand              random   builtin_players.Random
  shootnow    the holder shoots at once from where it holds the ball (the reference's throw: turning to a facing its
              table covers), never walks with it; the others stand
  drive       the holder walks straight to 2.1 m from the ring (in or out; blocked for 1 s: stops) and shoots there
  reflex      every robot picks a floor ball up or chases the ball whenever it does not hold it; the holder shoots at
              once (as shootnow)

on a coach seat (formats match and duel: the level calibration plays the baselines against the scripted team) every
variant is CoachOf its per-robot players (camera: builtin_players.CoachReference, reference: CoachTruth)

skill necessity (the low level: the tools only, no skill developed)
  noskill     the reference with the boundary implementation's throw (lowlevel/boundary/throw.py)

capability sensitivity (weak, strong)
  A1 3D perception   a1_w, a1_s   the ball's position seen with N(0, 0.15 / 0.40 m) per axis and call
  A2 physics         a2_w, a2_s   the shot's ballistic model: drag 25 % low / no drag (low-10: the reference shoots
                                  its table's throws, the ballistic model is unused: no effect)
  A3 execution       a3_w, a3_s   the requested throw speed scattered N(0, 1 % / 2.5 %) per shot
  A4 time and delay  a4_w, a4_s   the hand's opening latency under-compensated: the open event 2 / 5 ms late
  B1 rules           b1_w, b1_s   travelling ignored / clearing ignored (shoots without clearing: no points)
  B2 strategy        b2_w, b2_s   no press (the defence keeps its spots, no chase) / no defence (stands still)
  B3 team play       b3_w, b3_s   no taker after the other team scores (no effect since the 16 check balls: a basket
                                  ends the check ball, nobody takes the ball) / no roles (every robot plays robot 1's
                                  spots)
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

import builtin_players as BP
import world as W

FORMAT = "team"
ACTION_LEVEL = "low"
DELAY = 0                         # core/local.py's loop: a command takes effect at once, every seat observes every 5
#                                   steps (the live service applies a command at the next 20 ms world step; the
#                                   reference's only time-critical act, the hand's opening, is scheduled in time)
LEVELS = [None]                   # no scripted opponent: the reference team is the opponent
REFERENCE = "reference"
REPLICAS = ["rep1", "rep2"]
BASELINES = ["stand", "random", "shootnow", "drive", "reflex"]
NECESSITY = ["noskill"]
SENSITIVITY = {"A1": ["a1_w", "a1_s"], "A2": ["a2_w", "a2_s"], "A3": ["a3_w", "a3_s"], "A4": ["a4_w", "a4_s"],
               "B1": ["b1_w", "b1_s"], "B2": ["b2_w", "b2_s"], "B3": ["b3_w", "b3_s"]}
VARIANTS = ([REFERENCE, "camera"] + REPLICAS + BASELINES + NECESSITY + [v for vs in SENSITIVITY.values() for v in vs])


class TruthRef(BP.Reference):
    """The reference with its camera replaced by the ball's true position (augment_view), plus one change (opt)."""

    def __init__(self, spec, seat, seed=0, skill=None, opt=None):
        super().__init__(spec, seat, seed, skill)
        self.opt = dict(opt or {})
        self.noise_rng = np.random.default_rng(int(seed) * 7907 + sum(map(ord, seat)) + 11)
        self.truth_src = None  # a coach seat's: the truth of its view (CoachTruth)

    def perceive(self, view, st, t):
        if st["has_ball"]:
            return
        b = np.array(view["truth_ball"] if "truth_ball" in view else self.truth_src(), float)
        sd = self.opt.get("ball_noise_m")
        if sd:
            b = b + self.noise_rng.normal(0.0, sd, 3)
        self.note_ball(b, t)


class CoachTruth(BP.CoachReference):
    """A coach seat (formats match, duel) of TruthRef players: the reference coach with the ball's true position."""

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.truth = None
        self.players = {n: TruthRef({**spec, "your_robot": n}, f"{seat}{n}", seed) for n in self.robots}
        for p in self.players.values():
            p.truth_src = lambda: self.truth

    def act(self, view):
        self.truth = view.get("truth_ball")
        return super().act(view)


class Weak(TruthRef):
    """The reference with one weakening (opt cap, lvl 1 weak / 2 strong) or a replica (opt rep)."""

    def __init__(self, spec, seat, seed=0, skill=None, opt=None):
        super().__init__(spec, seat, seed, skill, opt)
        cap, lvl = self.opt.get("cap"), int(self.opt.get("lvl", 0))
        self.cap, self.lvl = cap, lvl
        self.exec_rng = np.random.default_rng(int(seed) * 104729 + sum(map(ord, seat)) + 7)
        if cap == "a1":
            self.opt["ball_noise_m"] = (0.15, 0.40)[lvl - 1]
        if cap == "a2":
            self.bal = BP.Ballistics(spec)
            self.bal.k = self.bal.k * 0.75 if lvl == 1 else 0.0
        if cap == "b3" and lvl == 2:
            self.me = 1

    def throw(self, st, t, req):
        if self.cap == "a3":
            sd = (0.01, 0.025)[self.lvl - 1]
            req = (round(req[0] * (1.0 + self.exec_rng.normal(0.0, sd)), 3), req[1], req[2], *req[3:])
        return super().throw(st, t, req)

    def _call_skill(self, name, *args, **kw):
        cmd = super()._call_skill(name, *args, **kw)
        if self.cap == "a4" and isinstance(cmd, dict) and cmd.get("grip"):
            late = (0.002, 0.005)[self.lvl - 1]
            cmd = dict(cmd, grip=[[round(e[0] + late, 3), *e[1:]] if e[2] == "open" else e for e in cmd["grip"]])
        return cmd

    def act(self, view):
        now = view["state"]
        st, ref = now.get("robot"), now.get("referee") or {}
        if self.cap == "b1" and st is not None and st.get("has_ball"):
            if self.lvl == 1 and st.get("dribble") == "ended":  # travelling ignored: as if the dribble went on
                st = dict(st, dribble="dribbling")
            if self.lvl == 2:  # clearing ignored: as if the ball were always cleared
                ref = dict(ref, cleared=True)
            now = dict(now, robot=st, referee=ref)
            view = dict(view, state=now)
        if self.cap == "b2" and st is not None and not st.get("has_ball") and st.get("fallen") is not True:
            if self.situation(now, ref)[0] == "theirs":
                if self.lvl == 2:  # no defence: stand where it is
                    self.perceive(view, st, float(now.get("t", 0.0)))
                    return self.stand(st)
                self._no_step = True
        if self.cap == "b3" and self.lvl == 1 and st is not None and not st.get("has_ball") \
                and self.situation(now, ref)[0] == "take" and self.me == BP.TAKER:
            self.perceive(view, st, float(now.get("t", 0.0)))  # no taker: robot 1 stays where it is
            return self.ready(st, "ready", "open") or self.stand(st)
        cmd = super().act(view)
        self._no_step = False
        return self._rep(cmd)

    def chase(self, st, b, vmax=0.5):
        if getattr(self, "_no_step", False):  # b2 weak: the defence keeps its spot (no press, no chase)
            spot = BP.DEFENCE.get(self.me, BP.DEFENCE[1])
            p = st["pose"]
            face = math.atan2(b[1] - p["y"], b[0] - p["x"])
            return self.ready(st, "catch", "close") or BP.walk_to(st, spot, face=face, vmax=0.6, tol=0.08)
        return super().chase(st, b, vmax)

    def offence(self, st, ref, t):
        if self.cap == "b1" and self.lvl == 2 and self.mode != "throw" and st.get("ball_hand") == "right" \
                and self.arms == "carry":
            p = st["pose"]
            r = math.hypot(p["x"], p["y"])
            if r < 2.0 and BP.shot_request(st, self.spec, self.bal) is None:  # too close to shoot: out to 2.1 m
                out = np.array([p["x"], p["y"]]) / max(r, 1e-6) * 2.1
                if r < 0.3:
                    out = np.array([2.1, 0.0])
                return BP.walk_to(st, out, face=math.atan2(-p["y"], -p["x"]), vmax=0.5, tol=0.05)
        return super().offence(st, ref, t)

    def _rep(self, cmd):
        rep = self.opt.get("rep")
        if rep and isinstance(cmd, dict) and cmd.get("type") == "walk" and "waist" not in cmd:
            v = list(cmd["v"])
            i = 0 if rep == 1 else 2
            if v[i] != 0.0:
                v[i] = round(v[i] + 0.001, 3)
                cmd = dict(cmd, v=v)
        return cmd


class ShootNow(TruthRef):
    """The holder shoots at once from where it holds the ball (the reference's throw: turning to a facing its table
    covers), never walking with it; the others stand (opt reflex: they pick a floor ball up, else chase the ball; opt
    drive: the holder first walks to 2.1 m from the ring)."""

    def act(self, view):
        now = view["state"]
        st = now.get("robot")
        if st is None or st.get("fallen"):
            return None
        t = float(now.get("t", 0.0))
        self.placement(now, t)
        if not st.get("has_ball"):
            self.drive_done, self.track = False, []
        if st.get("has_ball") or self.mode in ("throw", "pickup"):
            return super().act(view)
        self.perceive(view, st, t)
        if self.opt.get("reflex") and self.ball is not None:
            fb = self.pick_target(st, t, None)
            if fb is not None:
                return self.pickup(st, t, fb)
            return self.chase(st, self.ball[0])
        return self.ready(st, "ready", "open") or self.stand(st)

    def offence(self, st, ref, t):
        if self.mode in ("throw", "pickup") or st.get("ball_hand") == "left" or self.arms != "carry":
            return super().offence(st, ref, t)
        if any(pl["done"] < pl["rows"] for pl in st.get("plans", {}).values()):
            return None
        p = st["pose"]
        if self.opt.get("drive") and not getattr(self, "drive_done", False):
            r = math.hypot(p["x"], p["y"])
            self.track = [(tt, x, y) for tt, x, y in self.track if t - tt <= 1.0] + [(t, p["x"], p["y"])]
            blocked = t - self.track[0][0] > 0.9 and math.hypot(p["x"] - self.track[0][1],
                                                                p["y"] - self.track[0][2]) < 0.1
            if abs(r - 2.1) > 0.08 and not blocked:
                tgt = np.array([p["x"], p["y"]]) / r * 2.1 if r > 0.3 else np.array([2.1, 0.0])
                return BP.walk_to(st, tgt, face=math.atan2(tgt[1] - p["y"], tgt[0] - p["x"]) if r > 2.6 else
                                  math.atan2(-p["y"], -p["x"]), vmax=0.6, tol=0.05)
            self.drive_done = True
        return self.shoot(st, ref, t, walk=False)


def _boundary(seat):
    path = Path(BP.__file__).resolve().parent / "lowlevel" / "boundary" / "throw.py"
    sp = importlib.util.spec_from_file_location(f"boundary_throw_{seat}", path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


CAPS = {f"{c.lower()}_{w}": dict(cap=c.lower(), lvl=1 + (w == "s")) for c in SENSITIVITY for w in ("w", "s")}


class CoachOf(BP.CoachReference):
    """A coach seat (formats match, duel) of any variant's per-robot players (the level calibration plays the
    baselines in the match format): one player per robot as the team format's, under one seat (CoachReference's
    one act per call); the truth of the seat's view handed to the TruthRef-based ones."""

    def __init__(self, spec, seat, seed, make):
        super().__init__(spec, seat, seed)
        self.truth = None
        self.players = {n: make({**spec, "your_robot": n}, f"{seat}{n}") for n in self.robots}
        for p in self.players.values():
            if hasattr(p, "truth_src"):
                p.truth_src = lambda: self.truth

    def act(self, view):
        self.truth = view.get("truth_ball")
        return super().act(view)

    def review(self, reply):
        for p in self.players.values():
            if hasattr(p, "review"):
                p.review(reply)
        self.pending = {}
        return "stoppage", "screening variant coach: the same plan"


def make_player(variant, spec, seat, seed, delay, opts):
    if "your_robots" in spec and "your_robot" not in spec:  # a coach seat (formats match, duel)
        if variant == "camera":
            return BP.CoachReference(spec, seat, seed)
        if variant == REFERENCE:
            return CoachTruth(spec, seat, seed)
        if variant == "random":
            return BP.Random(spec, seat, seed)  # (draws one of its robots per call itself)
        return CoachOf(spec, seat, seed, lambda s, name: make_player(variant, s, name, seed, delay, opts))
    if variant == "camera":
        return BP.Reference(spec, seat, seed)
    if variant == REFERENCE:
        return TruthRef(spec, seat, seed)
    if variant in ("rep1", "rep2"):
        return Weak(spec, seat, seed, opt=dict(rep=int(variant[3])))
    if variant in CAPS:
        return Weak(spec, seat, seed, opt=CAPS[variant])
    if variant == "stand":
        return BP.Stand(spec, seat, seed)
    if variant == "random":
        return BP.Random(spec, seat, seed)
    if variant in ("shootnow", "drive", "reflex"):
        return ShootNow(spec, seat, seed, opt={variant: True} if variant != "shootnow" else {})
    if variant == "noskill":
        return TruthRef(spec, seat, seed, skill=_boundary(seat))
    raise ValueError(f"unknown variant {variant}")


_MATCH: list = []  # the match being played (summary() counts its events)


def augment_view(view, m, seat, player):
    """The ball's true position (screening only; every variant but the camera reference reads it)."""
    if not _MATCH or _MATCH[-1] is not m:
        _MATCH.append(m)
    view["truth_ball"] = [float(x) for x in m.w.ball_pos()]


def wants_images(player, m, seat):
    return type(player) in (BP.Reference, BP.RobotReference, BP.CoachReference)  # (a robot seat's: RobotReference)


def summary(result, players):
    """point_share and won for gates.py, and the team totals of docs/screening/basketball3x3.md §6 (A, B)."""
    sc = result.get("scores") or {}
    a, b = sc.get("A", 0), sc.get("B", 0)
    su = (result.get("final_fields") or {}).get("summary") or {}
    st = su.get("stats") or {}

    def tot(key, side):
        return sum(v.get(key, 0) for r, v in st.items() if r[0] == side)

    keys = ("fga", "fgm", "two_pm", "steals", "turnovers", "fouls", "falls", "catches", "passes", "rebounds")
    stops: dict = {}
    for x in su.get("stops") or []:
        for y in (x, x.get("last") if x.get("kind") == "end" else None):  # (the 16th check ball's own stoppage
            if y:                                                         # is the end's `last`, D2)
                k = f'{y.get("kind")}:{y.get("why", "")}'
                stops[k] = stops.get(k, 0) + 1
    w = _MATCH[-1].w if _MATCH else None
    ev = [e["ev"] for e in w.events] if w is not None else []
    # a level score is a draw here, whether the coin toss (the last resort, D2) decided it or the fixture allowed a
    # draw (core 0.5.2 draw_after): neither side won
    ff = result.get("final_fields") or {}
    level = bool(ff.get("level_score")) or result.get("decided_by") in ("coin_toss", "draw")
    return {"point_share": a / (a + b) if a + b else 0.5, "won": result.get("winner") == "A" and not level,
            "draw": level,
            **{k: [tot(k, "A"), tot(k, "B")] for k in keys}, "stops": stops,
            "handed": ev.count("handed"), "dribbles": ev.count("dribble"), "steal_ev": ev.count("steal"),
            **(_check_shots(w) if w is not None else {})}


def _check_shots(w):
    """The check balls and their shots (D5): a check-ball shot is the holder's first release, a shot, before any other
    possession, steal or stoppage; made when it is the holder's basket within 3 s (a basket ends the check ball, D2: its
    event comes in the step of the stoppage, the next check ball's start). Per team [attempts, made, the mean release
    time after the placement (s)]."""
    starts = sorted([(e["k"], e["team"]) for e in w.events if e["ev"] == "tipoff"]
                    + [(e["k"], e["restart"]) for e in w.events if e["ev"] == "stoppage"])
    ks = [k for k, _ in starts] + [10 ** 9]
    shot = {"A": [0, 0, []], "B": [0, 0, []]}
    for i, (k0, team) in enumerate(starts):
        holder = w.team_robots[team][0]
        ev = [e for e in w.events if k0 <= e["k"] <= ks[i + 1]]
        rel = next((e for e in ev if e["ev"] == "release" and e.get("robot") == holder), None)
        other = next((e for e in ev if e["ev"] in ("possession", "steal", "stoppage") and e["k"] > k0), None)
        if rel is None or rel.get("kind") != "shoot" or (other is not None and other["k"] < rel["k"]):
            continue
        s = shot[team]
        s[0] += 1
        s[2].append((rel["k"] - k0) * W.CONTROL_DT)
        bk = next((e for e in ev if e["ev"] == "basket" and e["k"] >= rel["k"]), None)
        if bk is not None and bk.get("robot") == holder and (bk["k"] - rel["k"]) * W.CONTROL_DT < 3.0:
            s[1] += 1
    return {"checks": len(starts),
            "check_shots": {t: v[:2] + [round(sum(v[2]) / len(v[2]), 2) if v[2] else None] for t, v in shot.items()}}
