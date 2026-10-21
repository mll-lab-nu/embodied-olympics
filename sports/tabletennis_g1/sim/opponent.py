"""The platform's opponent of format match (side B): a peer of the player (the fwspec decision of 2026-10-21 on
opponents: the same body, observations of the same kind and the same action interface as the track). It is a G1
with the same racket in the same world, driven through the same joint interface (g1world.Robot.command: 29 joint
targets at its own gains, the arbiter's limits) by the learned whole-body striker (lowlevel/reference/striker.py,
50 Hz, its command taking effect DELAY control steps after the state it read, as a player's at the declared reaction
delay); it decides with the planning of our reference player (lowlevel/reference/ttplan.py: flight fit, the G1's
contact choice, the aim, HITTER's blade velocity, the G1 serve repertoire).

What it perceives: the ball's position at 50 Hz, CAM_LAT control steps old (the cameras' declared latency), with a
Gaussian error of NOISE[level] metres per axis (a camera-only player's triangulation is about 1-2 cm), and the
bounces it hears; never the ball's velocity, spin or the player's commands. Its level sets only what it perceives and
how it decides, never its robot or controller:

  level   noise   decides after the player's contact   aim (depth from the net, off the centre line)   serves
  1       2.0 cm  0.32 s                                0.95 m, 0.05 m                                  mid
  2       1.2 cm  0.26 s                                0.85 m, 0.25 m                                  mid, wide_fh
  3       0.6 cm  0.20 s                                0.75 m, 0.40 m (away from the player)           all four

Every number is drawn from the match seed: the match replays bit for bit (its state is in the digest).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "lowlevel" / "reference"
if str(REF) not in sys.path:
    sys.path.insert(0, str(REF))

import striker as SK  # noqa: E402
import ttplan as TP  # noqa: E402

import g1world as GW  # noqa: E402

DT = GW.CONTROL_DT
CAM_LAT = 5                         # control steps: the cameras' declared latency (sport.toml [observation])
DELAY = 1                           # control steps from the state it read to its command (sport.toml reaction delay)
POLICY_EVERY = 2                    # the striker at 50 Hz
SETTLE_S = 1.8                      # serve: s at the serve stance before the toss
STRIKER = REF / "g1tt_striker.npz"
LEVELS = {
    1: dict(noise=0.020, react=0.34, refine=False, aim_y=0.95, aim_x=0.05, serves=("mid",), vp_max=1.4),
    2: dict(noise=0.012, react=0.30, refine=True, aim_y=0.85, aim_x=0.25, serves=("mid", "wide_fh"), vp_max=1.4),
    3: dict(noise=0.006, react=0.26, refine=True, aim_y=0.75, aim_x=0.40, serves=TP.SERVE_ORDER, vp_max=1.4),
}
VYS = (5.0, 4.6, 4.2, 3.8, 3.4, 3.0)
REFINE_BEFORE_BOUNCE = 0.03         # s: levels 2-3 plan again this long before the predicted bounce on their half
                                    # (all the flight seen so far; plans from the few frames after the bounce were
                                    # worse: a 12 of 14 loss of a mirror match, 2026-10-21)


class Opponent:
    def __init__(self, game, side: str, level: int, seed: int, lv: dict | None = None):
        if level not in LEVELS:
            raise ValueError(f"opponent level {level} not in {sorted(LEVELS)}")
        self.g, self.side, self.level = game, side, int(level)
        self.lv = dict(LEVELS[self.level], **(lv or {}))
        self.R = game.W.robots[side]
        self.S = SK.Striker(STRIKER)
        self.rng = np.random.default_rng([int(seed), 4242, self.level])
        self.home = GW.HOME.copy()
        self.queue: list = []              # (step, striker output)
        self.n_serves = 0
        self.shots: list[dict] = []        # its decisions (final.json)
        self.ball_hist: dict = {}          # step -> true ball position (own frame) while the ball is in view
        self.serve_plans: dict = {}
        for name in self.lv["serves"]:     # solved at construction (the match's build), not during play
            self._serve_plan(name)
        self.reset_point(0)

    # ------------------------------------------------------------------ bookkeeping
    def reset_point(self, k):
        self.S.reset()
        self.queue = []
        self.cmd = self.S.rest_command(self.home, k * DT)
        self.rest_base = self.home.copy()
        self.samples: list = []            # (t, X) of the current ball, own frame (noisy)
        self.ball_key = None
        self.plans = 0
        self.strike_k = None
        self.serve = None
        self.bounce_t = None
        self.t_bounce = None
        self.ball_hist = {}

    def new_point(self, k):
        self.reset_point(k)

    def heard(self, ev):
        """A ball contact the robot hears (the referee's event): its own bounce times the re-plan."""
        if ev["kind"] == f"table_{self.side}" and self.bounce_t is None:
            self.bounce_t = ev["k"] * DT

    def digest(self) -> str:
        h = hashlib.sha256(np.ascontiguousarray(self.S.last_act, dtype=np.float64).tobytes())
        h.update(json.dumps([self.n_serves, self.plans, self.strike_k, len(self.shots)], default=str).encode())
        h.update(json.dumps(self.rng.bit_generator.state, default=str).encode())
        return h.hexdigest()

    # ------------------------------------------------------------------ one control step (before the world steps)
    def control(self, k):
        g = self.g
        self._perceive(k)
        if g.rs["server"] == self.side and g.rs["serve_phase"] and not g.rs["serve"]["judge"]:
            self._serve(k)
        elif g.rs["server"] == self.side and g.rs["serve"]["toss"] is not None and self.serve and not self.serve["hit"]:
            self._serve_strike(k)
        else:
            self._rally(k)
        if self.strike_k is not None and k > self.strike_k + 2:
            self.strike_k = None
            self.cmd = self.S.rest_command(self.rest_base, k * DT)
        if k % POLICY_EVERY == 0 and not self.R.blocked():
            cmd = self.cmd
            if cmd["rest"] == 0 and self.strike_k is None:
                cmd["t_strike"] = max(cmd["t_strike"], k * DT + 0.5)     # the ready command stays 0.5 s ahead
            out = self.S(self.R.state(g.d), cmd, k * DT)
            self.queue.append((k + DELAY, out))
        while self.queue and self.queue[0][0] <= k:
            _k, out = self.queue.pop(0)
            self.R.command(g.d, q=out["q"], kp=out["kp"], kd=out["kd"])

    # ------------------------------------------------------------------ perception
    def _perceive(self, k):
        g = self.g
        live = g.rs["state"] == "live"
        if live:
            self.ball_hist[k] = GW.own(self.side, g.d.qpos[0:3])
        key = (g.rs["point"], g.rs["ball_id"])
        if key != self.ball_key:                       # a new ball (the toss, a strike): a new flight segment
            self.ball_key, self.samples, self.plans, self.bounce_t, self.t_bounce = key, [], 0, None, None
            self.played_k = g.rs["played_k"]
        kk = k - CAM_LAT
        if k % 2 == 0 and kk in self.ball_hist and kk >= self.played_k:
            X = self.ball_hist[kk] + self.rng.normal(0.0, self.lv["noise"], 3)
            self.samples.append((kk * DT, X))
        for old in [x for x in self.ball_hist if x < k - 50]:
            del self.ball_hist[old]

    # ------------------------------------------------------------------ the rally
    def _rally(self, k):
        g = self.g
        if g.rs["state"] != "live" or g.rs["expect"] != self.side or g.rs["last_hitter"] == self.side:
            return
        t_hit = g.rs["played_k"] * DT
        t = k * DT
        if self.plans == 0 and t < t_hit + self.lv["react"]:
            return
        if self.plans == 1 and not (self.lv["refine"] and self.t_bounce is not None
                                    and t >= self.t_bounce - REFINE_BEFORE_BOUNCE and self.bounce_t is None):
            return
        if self.plans >= 2:
            return
        pr = self._predict()
        self.plans += 1
        if pr is None:
            return
        tc, p, v, t_b = pr
        if tc - t < 0.12:
            return
        self.t_bounce = t_b
        ox = float(self.samples[0][1][0]) if self.samples else 0.0     # where the player struck it (own frame x)
        side = -1.0 if ox > 0.05 else (1.0 if ox < -0.05 else (-1.0 if p[0] > 0 else 1.0))
        aim = np.array([side * self.lv["aim_x"], self.lv["aim_y"]])
        best = None
        for vy in VYS:
            v_out, ok = TP.solve_out(p, aim, vy)
            if not ok:
                continue
            p_c, n, v_p = TP.paddle_for(p, v, v_out, tangential=False)
            sp = float(np.linalg.norm(v_p))
            if sp <= self.lv["vp_max"]:
                best = (p_c, n, v_p, vy)
                break
            if best is None or sp < np.linalg.norm(best[2]):
                best = (p_c, n, v_p, vy)
        if best is None:
            return
        p_c, n, v_p, vy = best
        base = self.S.base_for(p_c, self.R.state(g.d)["pelvis"][:2])
        k_strike = int(round(tc / DT))
        self.cmd = {"base": base, "p": p_c, "v": v_p, "n": n, "t_strike": k_strike * DT, "rest": 0}
        self.strike_k = k_strike
        self.rest_base = np.array([float(np.clip(base[0], -0.6, 0.6)), self.home[1]])
        self.shots.append({"k": int(k), "plan": self.plans, "k_strike": k_strike, "p": np.round(p_c, 3).tolist(),
                           "aim": aim.tolist(), "vy": vy, "n_samples": len(self.samples)})

    def _predict(self):
        """(t_contact, ball position, ball velocity, t of the bounce on its half) on the flight fitted to the noisy
        samples before the bounce (own frame), or None."""
        S = [(ts, X) for ts, X in self.samples if ts > self.played_k * DT + 0.005]
        if self.bounce_t is not None:
            S = [(ts, X) for ts, X in S if ts < self.bounce_t - 0.003]
        if len(S) < 3:
            return None
        fa = TP.fit_flight(S, fit_accel=True)
        if fa is None:
            return None
        pc = TP.predict_contact(fa[0], fa[1], fa[2], fa[3], need_bounce=True)
        if pc is None:
            return None
        P, V, b = TP.rollout(fa[1], fa[2], 0.002, int(1.6 / 0.002), bounce=True, a_extra=fa[3])
        own = [i for i in b if P[i, 1] < 0]
        t_b = fa[0] + own[0] * 0.002 if own else None
        return pc[0], pc[1], pc[2], t_b

    # ------------------------------------------------------------------ the service
    def _serve_plan(self, name):
        """The serve's plan (toss, stroke, stance): solved once per recipe, before play (never on the world thread)."""
        if name not in self.serve_plans:
            self.serve_plans[name] = TP.serve_plan((self.lv.get("recipes") or TP.G1_SERVES)[name])
        return self.serve_plans[name]

    def _serve(self, k):
        g = self.g
        sv = g.rs["serve"]
        if self.serve is None or self.serve["point"] != g.rs["point"]:
            names = self.lv["serves"]
            name = names[self.n_serves % len(names)]
            plan = self._serve_plan(name)
            self.serve = {"point": g.rs["point"], "name": name, "plan": plan, "move_k": k, "tossed": False,
                          "hit": False}
            if plan is not None:
                self.rest_base = np.asarray(plan[1]["stance"], float)
                self.cmd = self.S.rest_command(self.rest_base, k * DT)
        S = self.serve
        if S["plan"] is None or S["tossed"] or k < sv["open_k"]:
            return
        pel = self.R.state(g.d)["pelvis"][:2]
        settled = (np.max(np.abs(pel - self.rest_base)) < 0.06 and k - S["move_k"] >= int(round(SETTLE_S / DT)))
        if settled or k >= sv["deadline_k"] - 150:
            toss, _a = S["plan"]
            out = g.toss(self.side, toss["pos"], toss["height"])
            if "rejected" not in out:
                S["tossed"] = True
                self.n_serves += 1

    def _serve_strike(self, k):
        g = self.g
        S = self.serve
        toss = g.rs["serve"]["toss"]
        _t, a = S["plan"]
        k_hit = int(toss["k"]) + 10 + int(round(a["t_from_projection"] / DT))      # serve.TOSS_REST_STEPS = 10
        S["hit"] = True
        self.cmd = {"base": np.asarray(a["stance"], float), "p": np.asarray(a["pos"], float),
                    "v": np.asarray(a["vel"], float), "n": np.asarray(a["normal"], float), "t_strike": k_hit * DT,
                    "rest": 0}
        self.strike_k = k_hit
        self.shots.append({"k": int(k), "serve": S["name"], "k_strike": k_hit})
        self.rest_base = self.home.copy()
