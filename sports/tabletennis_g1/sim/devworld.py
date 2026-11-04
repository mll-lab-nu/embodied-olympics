"""Practice worlds of tabletennis_g1 (core/practice.py serves them; practice shows public content plus the sport's
declared non-official practice player: never the official opponent). A practice world is the match's own world (the
same G1s, joint interface, physics and referee) with the world seed 1 000 000 + S (S the practice seed) and one of:

  opponent "none"  the ball machine (`/set`): the other side is off the field (Chi 10-30: robot B is not built, not
                   a standing dummy; the world holds robot A, the ball, the table and the net: plugin.SOLO); every
                   unit one machine ball from behind the far end line to your half, judged exactly as in the match (a good return is
                   your point, anything else the machine's); you never serve; the world never ends (no game score:
                   units go on as long as balls are loaded). Both formats (a duel seat practises as seat A).
  opponent "practice_player"   the practice player (sport.toml [devworld.practice_player]; in its own container, core/practice_player.py):
                   the duel's world (both robots players' robots, the players' serving rules); you play your robot
                   (format match: robot A; format duel: your seat's) and the partner the other one through the same
                   joint layer, from that robot's own observation (and the ball's true position, declared: sport.toml
                   [devworld.practice_player] truth_state); a game to 11 under the duel's rules
                   (scene {"first": "you" | "opponent"}, default you); you see the duel seat's observation. Both formats.
                   The partner is a program of its own, not the official opponent at any level.
  opponent "self"  format duel only: the duel itself with both robots yours (acts {"A": [...], "B": [...]}), scene
                   {"first": "A" | "B"}.

The official opponent (format match's in-world robot B, any level) is never a practice opponent.

The machine draws its balls from a PUBLIC parameter distribution (presets easy / medium / hard; every range can be
overridden or fixed by the program), seeded by the practice seed and the /set call's ordinal; each ball is solved on
the venue's own ball model (ballmodel.py) to land where it was drawn. /set replies {"ok": true, "queued": n} only.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np

import g1world as GW

SEED0 = 1_000_000
OPPONENTS = ("none", "practice_player", "self")
PRACTICE_PLAYER = "practice_player"     # the practice player's opponent name (sport.toml [devworld.practice_player]; the framework's)
DT = GW.CONTROL_DT
BOUNDS = {"x0": (-0.70, 0.70),          # the machine's x behind the far end line (m)
          "y0": (1.40, 1.60),           # its distance behind the net (m)
          "z0": (0.15, 0.60),           # its height above the table (m)
          "land_x": (-0.70, 0.70),      # the landing on your half: x (m) ...
          "depth": (0.20, 1.30),        # ... and its distance from the net (m)
          "speed": (2.0, 7.0),          # the ball's speed as it leaves the machine (m/s)
          "spin": (0.0, 60.0)}          # spin magnitude (rad/s)
# preset speeds: a ball from 1.4-1.6 m behind the net, 0.15-0.6 m above the table, reaches your half only from about
# 4.5 m/s (the old easy 3.0-3.6 and medium 3.5-4.8 never landed one: every set was refused, 2026-10-27)
PRESETS = {"easy": {"x0": (-0.2, 0.2), "land_x": (-0.3, 0.3), "depth": (0.6, 0.9), "speed": (5.0, 5.6),
                    "spin": (0.0, 5.0)},
           "medium": {"x0": (-0.5, 0.5), "land_x": (-0.5, 0.5), "depth": (0.4, 1.1), "speed": (5.0, 6.2),
                      "spin": (0.0, 20.0)},
           "hard": {"x0": (-0.6, 0.6), "land_x": (-0.65, 0.65), "depth": (0.3, 1.25), "speed": (5.5, 7.0),
                    "spin": (5.0, 40.0)}}
DEFAULTS = {"y0": (1.45, 1.55), "z0": (0.25, 0.40)}
SPIN_KINDS = ("top", "back", "side", "top_side", "back_side")
MAX_BALLS = 50
MAX_QUEUE = 200
TRIES = 30
SET_DOC = ("ball machine (opponent none): {balls: 1-50, preset: easy|medium|hard (default medium), and optionally x0, y0, "
           "z0 (the machine behind the far end line), land_x, depth (the landing on your half: x and the distance from "
           "the net), speed (m/s off the machine), spin (rad/s), each a number or [lo, hi], spin_kind (top|back|side|"
           "top_side|back_side or a list), gap_s (0.8-5 s after the previous unit)}; the balls queue, one per unit; "
           "reply {ok, queued}")


class Refused(Exception):
    """Raised as core.sport.Refused by the plugin."""


def config(cfg, seat: str, opponent: str, seed: int, scene: dict | None, refused=Refused):
    try:
        S = int(seed)
    except (TypeError, ValueError):
        raise refused("seed must be an integer in [0, 1000000)")
    if not 0 <= S < SEED0:
        raise refused("seed must be an integer in [0, 1000000)")
    scene = dict(scene or {})
    duel = len(cfg.seats) > 1
    if set(scene) - {"first"}:
        raise refused("scene: only {first: ...} (opponent practice_player: you | opponent; opponent self: A | B)")
    params = {k: v for k, v in (cfg.params or {}).items() if k != "practice"}
    if opponent == PRACTICE_PLAYER:                                         # the duel's world, the partner on the other robot
        me = seat if duel and seat in ("A", "B") else "A"
        other = "B" if me == "A" else "A"
        first = scene.get("first", "you")
        if first not in ("you", "opponent"):
            raise refused("scene.first must be you or opponent (opponent practice_player)")
        return dataclasses.replace(cfg, format="duel", seats=("A", "B"), seed=SEED0 + S, level=None, sides=None,
                                   platform=None, first=me if first == "you" else other,
                                   params={**params, "practice": {"opponent": PRACTICE_PLAYER, "seat": me, "practice_player": other}})
    if opponent == "self":
        if not duel:
            raise refused("opponent self: only in format duel (both robots under your control)")
        first = scene.get("first") or cfg.first or "A"
        if first not in ("A", "B"):
            raise refused("scene.first must be A or B")
        return dataclasses.replace(cfg, seed=SEED0 + S, first=first,
                                   params={**params, "practice": {"opponent": "self", "seat": seat}})
    if opponent != "none":
        raise refused(f"opponent must be one of {list(OPPONENTS if duel else OPPONENTS[:2])} (practice offers the "
                      "ball machine, the practice player and, in format duel, both robots yours; never the official "
                      "opponent)")
    if scene:
        raise refused("opponent none: no scene (the machine feeds every ball)")
    return dataclasses.replace(cfg, format="match", seats=("A",), seed=SEED0 + S, first="A", level=None,
                               params={**params, "practice": {"opponent": "none", "seat": seat, "duel_shape": duel}},
                               sides=None, platform=None)


def seats(cfg_p, seat) -> tuple[str, ...]:
    """The seats the practising seat controls in its practice world (opponent practice_player: its own; the partner the other)."""
    pr = (cfg_p.params or {}).get("practice") or {}
    if pr.get("opponent") == PRACTICE_PLAYER:
        return (pr["seat"],)
    return ("A", "B") if pr.get("opponent") == "self" else ("A",)


def _range(name, v):
    lo, hi = BOUNDS[name]
    if isinstance(v, bool):
        raise Refused(f"{name}: a number or [lo, hi]")
    if isinstance(v, (int, float)):
        v = [v, v]
    if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                                 and np.isfinite(x) for x in v)):
        raise Refused(f"{name}: a number or [lo, hi]")
    a, b = float(v[0]), float(v[1])
    if a > b or a < lo - 1e-9 or b > hi + 1e-9:
        raise Refused(f"{name}: within [{lo}, {hi}] and lo <= hi")
    return a, b


def parse_set(body: dict) -> dict:
    known = {"id", "balls", "preset", "spin_kind", "gap_s", *BOUNDS}
    bad = sorted(set(body) - known)
    if bad:
        raise Refused(f"unknown fields {bad}; {SET_DOC}")
    n = body.get("balls", 1)
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_BALLS:
        raise Refused(f"balls: an integer 1-{MAX_BALLS}")
    preset = body.get("preset", "medium")
    if preset not in PRESETS:
        raise Refused(f"preset: one of {list(PRESETS)}")
    r = dict(PRESETS[preset])
    r.update(DEFAULTS)
    for k in BOUNDS:
        if k in body:
            r[k] = _range(k, body[k])
    kinds = body.get("spin_kind", list(SPIN_KINDS))
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if not isinstance(kinds, list) or not kinds or any(k not in SPIN_KINDS for k in kinds):
        raise Refused(f"spin_kind: one of {list(SPIN_KINDS)} or a list of them")
    gap = body.get("gap_s", 0.8)
    if isinstance(gap, bool) or not isinstance(gap, (int, float)) or not 0.8 <= gap <= 5.0:
        raise Refused("gap_s: 0.8-5 s")
    return {"n": n, "ranges": r, "kinds": kinds, "gap_s": float(gap)}


def _spin(kind, mag):
    """World spin of a ball travelling towards -y (top spin turns about -x for it)."""
    top = np.array([-1.0, 0.0, 0.0])
    side = np.array([0.0, 0.0, 1.0])
    v = {"top": top, "back": -top, "side": side, "top_side": (top + side) / np.sqrt(2),
         "back_side": (-top + side) / np.sqrt(2)}[kind]
    return v * mag


class Machine:
    """The ball machine of a practice world with opponent none (module docstring)."""

    def __init__(self, game, seed):
        import ballmodel
        self.g = game
        self.seed = int(seed)
        self.bm = ballmodel.BallModel()
        self.queue: list = []
        self.n_set = 0
        self.fed = 0
        self.gap = 0.8
        game.machine = self                 # the referee: no service, no serve clock (g1duel.Game)

    def load(self, body: dict) -> dict:
        P = parse_set(body)
        rng = np.random.default_rng([self.seed, 77, self.n_set])
        self.n_set += 1
        if len(self.queue) + P["n"] > MAX_QUEUE:
            raise Refused(f"at most {MAX_QUEUE} balls queued")
        out = []
        for _ in range(P["n"]):
            for _try in range(TRIES):
                u = {k: rng.uniform(*P["ranges"][k]) for k in P["ranges"]}
                kind = P["kinds"][int(rng.integers(len(P["kinds"])))]
                ball = self._solve(u, kind)
                if ball is not None:
                    out.append(ball)
                    break
            else:
                raise Refused("no ball of these ranges lands on your half: widen them")
        self.queue += out
        self.gap = P["gap_s"]
        return {"queued": len(out)}

    def _solve(self, u, kind):
        """The launch velocity from the machine (world frame: the far end, y > 0) that lands at (land_x, -depth) with
        the drawn speed, on the venue's ball model (Newton on the launch direction)."""
        p0 = np.array([u["x0"], u["y0"], u["z0"]])
        tgt = np.array([u["land_x"], -u["depth"]])
        w = _spin(kind, u["spin"])
        d = np.r_[tgt - p0[:2], 0.0]
        d /= np.linalg.norm(d)
        az, el = np.arctan2(d[1], d[0]), 0.05
        sp = u["speed"]

        def land(az, el):
            v = sp * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            P, V, W, first = self.bm.rollout(p0, v, w, 2500, stop_at_contact=True)
            if first is None or first[1] != "table_own":
                return None, v
            return first[2][:2], v
        for _ in range(20):
            L, v = land(az, el)
            if L is None:
                el += 0.04
                continue
            e = L - tgt
            if np.linalg.norm(e) < 0.01:
                return {"p": p0.tolist(), "v": v.tolist(), "w": w.tolist()}
            J = np.zeros((2, 2))
            for c, dd in enumerate(((1e-3, 0.0), (0.0, 1e-3))):
                L2, _ = land(az + dd[0], el + dd[1])
                if L2 is None:
                    return None
                J[:, c] = (L2 - L) / 1e-3
            try:
                st = np.linalg.solve(J, e)
            except np.linalg.LinAlgError:
                return None
            az -= float(np.clip(st[0], -0.2, 0.2))
            el -= float(np.clip(st[1], -0.2, 0.2))
        return None

    def before_step(self):
        """At the start of a unit (the robots reset, READY_STEPS later or gap_s after the previous unit): the next
        queued ball leaves the machine, played by side B."""
        g = self.g
        rs = g.rs
        if rs["state"] != "ready" or not self.queue:
            return
        wait = max(int(round(self.gap / DT)), 1)
        if g.k < rs["hold_from"] + wait:
            return
        b = self.queue.pop(0)
        self.fed += 1
        d = g.d
        d.qpos[0:3] = b["p"]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[0:3] = b["v"]
        d.qvel[3:6] = b["w"]
        rs.update(state="live", serve_phase=False, server="B", receiver="A", last_hitter="B", expect="A",
                  bounces={"A": 0, "B": 0}, played_k=g.k, last_event_k=g.k, hits_in_point=1)
        rs["ball_id"] += 1
        rs["serve"]["phase"] = "in play"

    def digest(self) -> str:
        return hashlib.sha256(json.dumps([self.queue, self.n_set, self.fed], sort_keys=True).encode()).hexdigest()

    def summary(self) -> dict:
        return {"balls_fed": self.fed, "queued": len(self.queue), "sets": self.n_set}
