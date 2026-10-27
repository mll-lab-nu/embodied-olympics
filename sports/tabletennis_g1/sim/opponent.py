"""The platform's opponent of format match (side B): a peer of the player (the fwspec decision of 2026-10-21 on
opponents: the same body, observations of the same kind and the same action interface as the track). It is a G1
with the same racket in the same world, driven through the same joint interface (g1world.Robot.command: 29 joint
targets at its own gains, the arbiter's limits) by the learned whole-body striker (lowlevel/reference/striker.py,
50 Hz, its command taking effect DELAY control steps after the state it read, as a player's at the declared reaction
delay); it decides with the planning of our reference player: the flight fit and the serve repertoire of
lowlevel/reference/ttplan.py and the capability-aware stroke choice of lowlevel/reference/rallyplan.py (contacts on
the predicted arc x aims x outgoing speeds, ranked by the striker's own measured capability, g1tt_capnet.npz, with a
preference for the level's aim). After each stroke it walks back to its ready stance (x within 0.6 m of the centre
line, at home depth) until the next ball.

What it perceives: the ball's position at 50 Hz, CAM_LAT control steps old (the cameras' declared latency), with a
Gaussian error of NOISE[level] metres per axis (a camera-only player's triangulation is about 1-2 cm), and the
bounces it hears; never the ball's velocity, spin or the player's commands (levels 1-3). Its level sets only what it
perceives and how it decides, never its robot or controller:

  level   noise   first plan after the player's contact   re-plans                      aims (depth, off the centre)
  1       2.0 cm  0.34 s                                  1 (before its bounce)         0.95 m, 0.05 m; 6 central aims
  2       1.2 cm  0.30 s                                  3, the arc corrected after    0.85 m, 0.25 m; 10 aims
                                                          its bounce
  3       0.6 cm  0.26 s                                  7, corrected after its bounce 0.75 m, 0.40 m away from the
                                                                                        player; all 15 aims
  4 BOSS  none    0.10 s                                  9                             0.80 m, 0.45 m away; all 15
  (not official; GROUND TRUTH: the ball's true position, velocity and spin, no latency, rolled out in the venue's own
  ball model sim/ballmodel.py)

Serves: level 1 one central serve, level 2 two, levels 3-4 three (ttplan.SERVE_ORDER).
Every number is drawn from the match seed: the match replays bit for bit (its state is in the digest).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "lowlevel" / "reference"
if str(REF) not in sys.path:
    sys.path.insert(0, str(REF))

import capability as CAP  # noqa: E402
import rallyplan as RP  # noqa: E402
import striker as SK  # noqa: E402
import ttplan as TP  # noqa: E402

import g1world as GW  # noqa: E402

DT = GW.CONTROL_DT
CAM_LAT = 5                         # control steps: the cameras' declared latency (sport.toml [observation])
DELAY = 1                           # control steps from the state it read to its command (sport.toml reaction delay)
POLICY_EVERY = 2                    # the striker at 50 Hz
SETTLE_S = 1.8                      # serve: s at the serve stance before the toss
STRIKER = REF / "g1tt_striker.npz"
CAPNET = REF / "g1tt_capnet.npz"   # the striker's capability (network form of its table: rallyplan.Planner)
_PLANNERS: dict = {}
_AIMS1 = [(x, y) for y in (0.80, 1.05) for x in (-0.25, 0.0, 0.25)]
_AIMS2 = [(x, y) for y in (0.80, 1.05) for x in (-0.50, -0.25, 0.0, 0.25, 0.50)]
LEVELS = {
    1: dict(noise=0.020, react=0.34, refine=False, aim_y=0.95, aim_x=0.05, serves=("mid",), vp_max=1.4,
            planner="cap", max_plans=2, replan_s=0.10, post=False, aims=_AIMS1, vys=(4.4, 3.8, 3.2)),
    2: dict(noise=0.012, react=0.30, refine=True, aim_y=0.85, aim_x=0.25, serves=("mid", "wide_fh"), vp_max=1.4,
            planner="cap", max_plans=4, replan_s=0.08, post=True, aims=_AIMS2, vys=None),
    3: dict(noise=0.006, react=0.26, refine=True, aim_y=0.75, aim_x=0.40, serves=TP.SERVE_ORDER, vp_max=1.4,
            planner="cap", max_plans=8, replan_s=0.06, post=True, aims=None, vys=None),
    # BOSS (level 4, not official): GROUND TRUTH - the ball's true state (position, velocity and spin, no camera
    # latency, no noise) rolled out in the venue's own ball model; decides 0.10 s after the player's contact
    4: dict(noise=0.0, react=0.10, refine=True, aim_y=0.80, aim_x=0.45, serves=TP.SERVE_ORDER, vp_max=1.4,
            planner="cap", max_plans=10, replan_s=0.05, post=True, aims=None, vys=None, truth=True),
}
VYS = (5.0, 4.6, 4.2, 3.8, 3.4, 3.0)
V_GAIN = RP.V_GAIN                  # the capability planner's blade velocity x V_GAIN is commanded (rallyplan.py)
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
        self.decide_ms: list = []          # the wall time of each capability-aware decision (ms)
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
        self.other_bounce_t = None
        self.ball_serve = False
        self.first_cmd_t = None
        self.last_plan_t = None
        self.ball_hist = {}

    def new_point(self, k):
        self.reset_point(k)

    def heard(self, ev):
        """A ball contact the robot hears (the referee's event): its own bounce times the re-plan."""
        if ev["kind"] == f"table_{self.side}" and self.bounce_t is None:
            self.bounce_t = ev["k"] * DT
        elif ev["kind"] == f"table_{GW.OTHER[self.side]}" and self.other_bounce_t is None:
            self.other_bounce_t = ev["k"] * DT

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
            self.other_bounce_t, self.first_cmd_t, self.last_plan_t = None, None, None
            self.ball_serve = bool(g.rs["serve_phase"])      # this flight is a service (it bounces on both halves)
            self.played_k = g.rs["played_k"]
        kk = k - CAM_LAT
        if k % 2 == 0 and kk in self.ball_hist and kk >= self.played_k:
            X = self.ball_hist[kk] + self.rng.normal(0.0, self.lv["noise"], 3)
            self.samples.append((kk * DT, X))
        for old in [x for x in self.ball_hist if x < k - 50]:
            del self.ball_hist[old]

    # ------------------------------------------------------------------ the rally
    def planner(self):
        key = (str(CAPNET), self.lv.get("vp_max_cap", 1.8))
        if key not in _PLANNERS:
            _PLANNERS[key] = RP.Planner(CAP.Capability(CAPNET), vp_max=key[1])
        return _PLANNERS[key]

    def _rally(self, k):
        g = self.g
        if g.rs["state"] != "live" or g.rs["expect"] != self.side or g.rs["last_hitter"] == self.side:
            return
        if self.lv.get("planner", "cap") == "cap":
            return self._rally_cap(k)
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
                           "aim": aim.tolist(), "vy": vy, "n_samples": len(self.samples),
                           "ball": np.round(p, 3).tolist(), "n": np.round(n, 3).tolist(),
                           "v": np.round(v_p, 3).tolist()})

    def _rally_cap(self, k):
        """The capability-aware choice (lowlevel/reference/rallyplan.py): the first plan `react` s after the
        player's contact, then a re-plan every `replan_s` s up to `max_plans` plans while the contact is more than
        0.12 s away; after the bounce on its half (`post`: levels 2-3) the samples after it correct the arc."""
        g = self.g
        lv = self.lv
        t_hit = g.rs["played_k"] * DT
        t = k * DT
        if self.plans == 0 and t < t_hit + lv["react"]:
            return
        if self.plans >= lv.get("max_plans", 1):
            return
        if self.plans > 0 and (t - self.last_plan_t < lv.get("replan_s", 0.06) or
                               (self.strike_k is not None and self.strike_k * DT - t < 0.12)):
            return
        serve_in = self.ball_serve
        if serve_in and self.other_bounce_t is None:
            return                                         # a service before its bounce on the server's half
        start = self.other_bounce_t if serve_in else self.played_k * DT
        own_b = self.bounce_t if lv.get("post", False) else None
        S = self.samples if own_b is not None or self.bounce_t is None else \
            [(ts, X) for ts, X in self.samples if ts < self.bounce_t - 0.003]
        t0c = time.perf_counter()
        arc = self._true_arc(k) if lv.get("truth") else RP.predict_arc(S, start, own_b, sig_meas=max(lv["noise"], 0.003))
        self.plans += 1
        self.last_plan_t = t
        t_cmd = (k + DELAY) * DT
        cands = RP.arc_contacts(arc, t_min=t_cmd + 0.12, step_s=lv.get("step_s", 0.04))
        if not cands:
            return
        ox = float(self.samples[0][1][0]) if self.samples else 0.0     # where the player struck it (own frame x)
        p_mid = cands[len(cands) // 2][1]
        side = -1.0 if ox > 0.05 else (1.0 if ox < -0.05 else (-1.0 if p_mid[0] > 0 else 1.0))
        aim_pref = np.array([side * lv["aim_x"], lv["aim_y"]])
        P = self.planner()
        t_first = self.first_cmd_t if self.first_cmd_t is not None else t_cmd
        ch = P.choose(cands, t_first, aim_pref=aim_pref, aims=lv.get("aims"), vys=lv.get("vys"))
        self.decide_ms.append(round(1000 * (time.perf_counter() - t0c), 1))
        if ch is None:
            return
        if self.first_cmd_t is None:
            self.first_cmd_t = t_cmd
        p_c, n = ch["p"], ch["n"]
        v_p = ch["v"] * lv.get("v_gain", V_GAIN)           # the striker delivers ~3/4 of the commanded blade speed
        base = self.S.base_for(p_c, self.R.state(g.d)["pelvis"][:2])
        k_strike = int(round(ch["t"] / DT))
        self.cmd = {"base": base, "p": p_c, "v": v_p, "n": n, "t_strike": k_strike * DT, "rest": 0}
        self.strike_k = k_strike
        self.rest_base = np.array([float(np.clip(base[0], -0.6, 0.6)), self.home[1]])
        self.shots.append({"k": int(k), "plan": self.plans, "k_strike": k_strike, "p": np.round(p_c, 3).tolist(),
                           "aim": ch["aim"], "vy": ch["vy"], "n_samples": len(self.samples), "est": round(ch["est"], 3),
                           "ball": np.round(ch["ball"], 3).tolist(), "n": np.round(n, 3).tolist(),
                           "v": np.round(v_p, 3).tolist(), "post": arc[3]["n_post"]})

    def _true_arc(self, k):
        """The BOSS level's ground truth: the ball's true state now (position, velocity, spin; no camera latency, no
        noise) rolled out in the venue's own ball model (sim/ballmodel.py: the same MuJoCo ball, table and spin)."""
        if "bm" not in _PLANNERS:
            import ballmodel
            _PLANNERS["bm"] = ballmodel.BallModel()
        bm = _PLANNERS["bm"]
        p, v, w = self.g.W.ball()
        p, v, w = GW.own(self.side, p), GW.own(self.side, v), GW.own(self.side, w)
        n = 1400
        state0 = np.r_[0.0, p, 1.0, 0.0, 0.0, 0.0, v, w]
        states, dist = bm.native.rollout(bm.m, bm.d, state0, nstep=n)
        P, V = states[0][:, 1:4], states[0][:, 8:11]
        touch = dist[0][:, 0] <= 0                       # the table
        onset = np.flatnonzero(touch & ~np.r_[False, touch[:-1]])
        own = [i for i in onset if P[i, 1] < 0]
        if not own:
            return None
        i_b = own[0]
        later = [i for i in onset if i > i_b]
        floor = np.flatnonzero(dist[0][:, 2] <= 0)
        end = min([n - 1] + later + [int(j) for j in floor if j > i_b])
        T = k * DT + 0.001 * (1 + np.arange(i_b, end + 1))
        return T, P[i_b:end + 1].copy(), V[i_b:end + 1].copy(), {"n_post": -1, "truth": True}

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
