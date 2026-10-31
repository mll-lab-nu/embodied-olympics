"""The joint-level RL opponent of soccer_hsl (3 v 3; working name L4-RL, not an official level; RCB_LEVEL=4): a team
under joint control like the Engineer player's (12 leg joint targets per robot every 20 ms through the world's row
limiter, PD and T1 motor model; no walking policy, no kick skill of the high level), with three parts:

  gait   rl/joint/<version>/gait.npz: our own omnidirectional walking policy, trained with rsl_rl PPO on the joint
         level's GPU world (tools/pilots/soccer_joint/train_mjlab/hum_mjlab.py: the row limiter, PD at Booster's gains,
         the realistic T1 motors (torque-speed corner, I^2 t foldback, 1 kW bus), the near-rigid contact of
         soccer-2v2-11 = soccer_hsl, hidden dynamics, latency, pushes), with body-health terms (a clocked gait with
         ~8 cm swing-foot clearance, a minimum feet distance, soft joint limits, rows inside the row limiter and the
         joint ranges, joint speed below 0.8 x URDF, the motors' thermal state, foot slip). An MLP (ELU; normalizer
         mean/std/eps) from 47 inputs (projected gravity, body angular velocity x0.25, the velocity command vx vy wz,
         joint positions - Booster's stance, joint velocities x0.05, the last action, the gait clock sin / cos) to 12
         actions: row = stance + scale clip(a). NumPy float64 on the CPU, deterministic.
  rules  the scripted coach's rule handling (coach.Coach with the truth reference's parameters at our gait's speeds):
         the ready state's positions (HSL Law 7.1), standing still in set, the goalkeeper, the opponents' kick-offs
         and free kicks (avoidance region, Law 13), penalty kicks and the shoot-out, backing off a still ball (the
         game-stuck rules), yielding to opponents. Its kicks are played as walk-throughs (the dribble below): the
         joint level has no kick skill.
  plan   rl/joint/<version>/plan.npz (optional): every 0.2 s a tanh MLP picks one skill for each of the two field
         robots in role order (lead = the one that plays the ball, hysteresis; other): `coach` (the rules coach's own
         command), `rush`, `rush_left`, `rush_right` (behind the ball on the line to the goal centre / a corner, then
         walk through it: the dribble), `mid` (1 m goal side of the ball), `cover` (on the line ball -> own goal, near
         the own penalty area), `forward` (ahead of the ball for a rebound). Only in open play; the set pieces stay
         with the rules coach. Trained with PPO in the real soccer.World against the official levels and itself.

It reads the true state (World.truth and its own robots' joint states), like the truth reference.
"""
from __future__ import annotations

import math
import os

import numpy as np

import soccer as S
import coach as C

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "rl", "joint")
STANCE = np.array([-0.2, 0.0, 0.0, 0.4, -0.25, 0.0] * 2)        # Booster's default stance (the GPU world's DEFAULT_Q)
VMAX = dict(vx=(-0.8, 1.8), vy=(-0.7, 0.7), wz=(-1.6, 1.6))      # the gait's command ranges (its training ranges)
_V = os.environ.get("RLJ_VARIANT", "")                           # tuning experiments only (empty: the defaults)
KNOB = dict(gait="", vmax=1.3, vlat=0.5, wmax=1.3, rush_v=1.4, drib_v=1.3, drib_lat=0.22, drib_face=0.7, mid_d=1.0,
            mid_v=1.2, style="positional", macro_s=1.5, kick_v0=0.7, kick_v1=1.3, fixed="")
for _kv in filter(None, _V.replace(",", "+").split("+")):
    _k, _, _v = _kv.partition("=")
    KNOB[_k] = type(KNOB[_k])(_v) if not isinstance(KNOB[_k], str) else _v

LX, LY = S.HALF_L - 0.3, S.HALF_W - 0.3                         # the robots keep inside the field lines


class Gait:
    def __init__(self, path):
        z = np.load(path)
        self.mean, self.std, self.eps = (np.asarray(z[k], np.float64) for k in ("mean", "std", "eps"))
        n = sum(1 for k in z.files if k.startswith("w"))
        self.W = [np.asarray(z[f"w{i}"], np.float64) for i in range(n)]
        self.b = [np.asarray(z[f"b{i}"], np.float64) for i in range(n)]
        self.scale = float(z["action_scale"]) if "action_scale" in z.files else 0.6
        self.hz = float(z["gait_hz"]) if "gait_hz" in z.files else 1.6

    def __call__(self, x):
        x = (np.asarray(x, np.float64) - self.mean) / (self.std + self.eps)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x


def _rot_inv(q, v):
    """world vector v into the body frame of quaternion q (w, x, y, z)"""
    w, x = q[0], np.asarray(q[1:], float)
    t = 2.0 * np.cross(x, v)
    return v - w * t + np.cross(x, t)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _unit(a):
    return np.array([math.cos(a), math.sin(a)])


SKILLS = ("coach", "rush", "rush_left", "rush_right", "mid", "cover", "forward")
K = len(SKILLS)
DEFAULT_SKILLS = (SKILLS.index("rush"), SKILLS.index("coach"))   # the tuned plan: lead rushes (dribbles), other with the coach
DECIDE_EVERY = 10                                               # control steps between the plan's decisions (0.2 s)
ROB_F = 11
OBS_DIM = 4 + 3 * ROB_F + 2 * K + 3 * ROB_F + 8


class Plan:
    """the strategy layer: obs -> one skill per field robot (lead, other); tanh MLP (obs_mu/obs_sd, W*/b*), greedy"""

    def __init__(self, path):
        z = np.load(path)
        self.mu, self.sd = z["obs_mu"].astype(np.float64), z["obs_sd"].astype(np.float64)
        n = int(z["n_layers"])
        self.W = [z[f"W{i}"].astype(np.float64) for i in range(n)]
        self.b = [z[f"b{i}"].astype(np.float64) for i in range(n)]

    def logits(self, obs):
        x = np.clip((np.asarray(obs, np.float64) - self.mu) / self.sd, -10, 10)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
        return x.reshape(2, K)

    def __call__(self, obs):
        return [int(i) for i in np.argmax(self.logits(obs), axis=1)]


def open_play(w, team):
    """the plan's skills apply: playing, no kick-off before the ball is in play, no penalty kick, no shoot-out, no
    opponents' free kick before it is taken"""
    if w.state != "play" or w.pk is not None or w.pso:
        return False
    if w.ko and not w.ko["in_play"]:
        return False
    if w.fk and not w.fk["in_play"] and w.fk["team"] != team:
        return False
    return True


def plan_obs(w, team, tr, order, skills):
    """the strategy layer's input (team frame): the ball, own robots (keeper, lead, other; the field robots' skills),
    the opponents, the game"""
    ball, bv = np.asarray(tr["ball"], float), np.asarray(tr["ball_v"], float)
    o = [ball[0] / S.HALF_L, ball[1] / S.HALF_W, bv[0] / 3, bv[1] / 3]

    def robot(r):
        st = tr["robots"][r]
        xy = np.asarray(st["xy"], float)
        v = S.to_team(team, w.rob[r].vel(w.d))
        rel = ball - xy
        return [xy[0] / S.HALF_L, xy[1] / S.HALF_W, math.cos(st["yaw"]), math.sin(st["yaw"]), float(v[0]), float(v[1]),
                float(st["fallen"]), float(st["bench"]), rel[0] / 5, rel[1] / 5, math.hypot(*rel) / 5]
    gk = S.TEAM_ROBOTS[team][S.GOALKEEPER - 1]
    o += robot(gk)
    for j, r in enumerate(order):
        o += robot(r)
        o += [1.0 if skills is not None and skills[j] == s else 0.0 for s in range(K)]
    opps = sorted(S.TEAM_ROBOTS[S.OTHER[team]], key=lambda r: (math.hypot(*(np.asarray(tr["robots"][r]["xy"]) - ball)), r))
    for r in opps:
        o += robot(r)
    sc = w.score[team] - w.score[S.OTHER[team]]
    fk = w.fk if (w.fk and not w.fk["in_play"]) else None
    o += [float(np.clip(sc, -3, 3)) / 3, w.clock() / S.HALF_S, 1.0 if w.period == 2 else 0.0,
          1.0 if (w.ko and not w.ko["in_play"]) else 0.0,
          1.0 if fk is not None and fk["team"] == team else 0.0, 1.0 if fk is not None and fk["team"] != team else 0.0,
          1.0 if w.state == "play" else 0.0, 1.0 if open_play(w, team) else 0.0]
    return np.asarray(o, np.float32)


class _View:
    """the world as the rules coach sees it: our robots' programs and kicks are the joint team's own"""

    def __init__(self, w, jt):
        self._w, self._jt = w, jt

    def __getattr__(self, k):
        return getattr(self._w, k)

    @property
    def prog(self):
        return self._jt.prog_view(self._w)

    def kicking(self, name):
        return name in self._jt.macro if name[0] == self._jt.team else self._w.kicking(name)

    def truth(self, team):
        tr = self._w.truth(team)
        for r in S.TEAM_ROBOTS[self._jt.team]:
            tr["robots"][r]["kicking"] = r in self._jt.macro
        return tr


class JointTeam:
    """coach.Coach's interface for a team under joint control (the World puts the coach's team under joint control)."""
    joint = True

    def __init__(self, team, version="v1", policy=None):
        self.team = team
        self.gait = Gait(os.path.join(DIR, KNOB["gait"] or version, "gait.npz"))
        pp = os.path.join(DIR, version, "plan.npz") if version else ""
        self.policy = policy if policy is not None else (Plan(pp) if pp and os.path.exists(pp) else None)
        self.coach = C.Coach(team, "reference")
        self.coach.lv = dict(C.COACH_LEVELS["reference"], vmax=KNOB["vmax"], vlat=KNOB["vlat"], wmax=KNOB["wmax"])
        self.coach.style = KNOB["style"]
        self.reset()

    def reset(self):
        mine = S.TEAM_ROBOTS[self.team]
        self.coach.reset()
        self.order = [r for r in mine if r != mine[S.GOALKEEPER - 1]]
        self.k_switch = -10 ** 9
        self.phase = {r: 0.0 for r in mine}
        self.act = {r: np.zeros(12) for r in mine}
        self.was_down = {r: True for r in mine}
        self.prog = {r: dict(type="stand") for r in mine}
        self.macro = {}                               # robot -> the walk-through of a coach kick under way
        self.skills = None                            # set by the strategy layer (or from outside: training)
        if KNOB["fixed"]:                             # tuning only: fixed skills "lead/other" by name
            self.skills = [SKILLS.index(x) for x in KNOB["fixed"].split("/")]
        self.obs = None
        self.cmd = {}                                 # the last velocity commands (diagnostics)

    def prog_view(self, w):
        return {r: (self.prog[r] if r[0] == self.team else w.prog[r]) for r in S.ROBOTS}

    # ------------------------------------------------------------------ the plan (team frame)
    def _update_order(self, tr, k):
        rob, ball = tr["robots"], np.asarray(tr["ball"], float)

        def cost(r):
            st = rob[r]
            if st["fallen"] or st["bench"]:
                return 1e9
            xy = np.asarray(st["xy"], float)
            return float(np.hypot(*(xy - ball))) + (0.7 if xy[0] > ball[0] + 0.3 else 0.0)
        lead, other = self.order
        cl, co = cost(lead), cost(other)
        if (cl >= 1e9 and co < 1e9) or (co + 1.0 < cl and (k - self.k_switch) * S.CONTROL_DT > 5.0):
            self.order = [other, lead]
            self.k_switch = k

    @staticmethod
    def _go(pos, yaw, target, face, opps, speed):
        """the velocity command (body frame, m/s, rad/s) toward target, facing face, yielding to opponents"""
        target = np.array([float(np.clip(target[0], -LX, LX)), float(np.clip(target[1], -LY, LY))])
        err = target - pos
        v = err * 2.0
        mag = float(np.hypot(*v))
        if mag > speed:
            v *= speed / mag
        for ob in sorted(opps, key=lambda q: float(np.hypot(*(q - pos))))[:4]:
            od = ob - pos
            dd = float(np.hypot(*od))
            if .08 < dd < 1.05:
                toward = od / dd
                closing = float(v @ toward)
                allowed = .06 if dd < .7 else .06 + (dd - .7) * 1.3
                if closing > allowed:
                    v = v - (closing - allowed) * toward
                    tangent = np.array([-toward[1], toward[0]])
                    if tangent @ err < 0:
                        tangent = -tangent
                    v = v + tangent * .25
        wz = float(np.clip(_wrap(face - yaw) * 2.5, *VMAX["wz"]))
        vx, vy = float(v @ _unit(yaw)), float(v @ _unit(yaw + math.pi / 2))
        if float(np.hypot(*err)) < .04 and abs(wz) < .08:
            return np.zeros(3)
        return np.array([np.clip(vx, *VMAX["vx"]), np.clip(vy, *VMAX["vy"]), wz])

    def _rush(self, pos, yaw, b, opps, aim=None, drib_v=None):
        """behind the ball on the line ball -> aim, then walk through it toward the aim (the dribble)"""
        aim = np.array([S.HALF_L, 0.0]) if aim is None else np.asarray(aim, float)
        delta = b - pos
        dist = float(np.hypot(*delta))
        u = aim - b
        shot = math.atan2(u[1], u[0])
        f, l = _unit(shot), _unit(shot + math.pi / 2)
        rel = pos - b
        behind, lat = float(rel @ f), float(rel @ l)
        if behind < -0.05 and abs(lat) < KNOB["drib_lat"] and abs(_wrap(shot - yaw)) < KNOB["drib_face"]:
            near = [o for o in opps if float(np.hypot(*(o - pos))) < 0.6]
            return self._go(pos, yaw, b + 0.8 * f, shot, near, drib_v or KNOB["drib_v"])   # through the ball
        if behind > -0.25 and dist < 1.2:                                  # wrong side: around it
            side = 1 if lat >= 0 else -1
            return self._go(pos, yaw, b - 0.55 * f + side * 0.55 * l, shot, opps, 1.2)
        target = b - 0.35 * f
        face = shot if dist < 1.0 else math.atan2(delta[1], delta[0])
        return self._go(pos, yaw, target, face, opps, KNOB["rush_v"] if dist > 1.0 else 0.8)

    def _skill(self, name, pos, yaw, b, opps):
        face = math.atan2(b[1] - pos[1], b[0] - pos[0])
        own = np.array([-S.HALF_L, 0.0])
        if name == "rush":
            return self._rush(pos, yaw, b, opps)
        if name == "rush_left":
            return self._rush(pos, yaw, b, opps, aim=(S.HALF_L, 0.8))
        if name == "rush_right":
            return self._rush(pos, yaw, b, opps, aim=(S.HALF_L, -0.8))
        if name == "mid":
            u = own - b
            return self._go(pos, yaw, b + KNOB["mid_d"] * u / max(float(np.hypot(*u)), 1e-6), face, opps, KNOB["mid_v"])
        if name == "cover":
            gx = -S.HALF_L + 3.6
            gy = float(np.clip(b[1] * (gx + S.HALF_L) / max(.5, b[0] + S.HALF_L), -1.5, 1.5))
            if float(np.hypot(*(b - pos))) < .7 and pos[0] < b[0] and b[0] < gx + 1.0:
                return self._rush(pos, yaw, b, opps)
            return self._go(pos, yaw, np.array([min(gx, b[0] - 0.8), gy]), face, opps, 1.2)
        # forward: ahead of the ball toward the opponents' goal, for a rebound
        u = np.array([S.HALF_L, 0.0]) - b
        return self._go(pos, yaw, b + 1.5 * u / max(float(np.hypot(*u)), 1e-6), face, opps, 1.2)

    def _macro(self, w, r, pos, yaw, b, opps):
        """a coach kick played as a walk-through toward the kick's direction; None when over"""
        m = self.macro[r]
        dist = float(np.hypot(*(b - pos)))
        if (w.k - m["k0"]) * S.CONTROL_DT > KNOB["macro_s"] or (dist > 1.0 and (w.k - m["k0"]) > 10) or \
                w.state not in ("play", "kickoff"):
            del self.macro[r]
            return None
        v = KNOB["kick_v0"] + (KNOB["kick_v1"] - KNOB["kick_v0"]) * m["power"]
        return self._rush(pos, yaw, b, opps, aim=b + 5.0 * m["u"], drib_v=v)

    def commands(self, w, tr):
        """the velocity command of each own robot (team frame plan; robot frame command); None = no row (down)"""
        team = self.team
        mine = S.TEAM_ROBOTS[team]
        rob = tr["robots"]
        b = np.asarray(tr["ball"], float)
        opps = [np.asarray(rob[o]["xy"], float) for o in rob if o[0] != team and not rob[o]["bench"]]
        view = _View(w, self)
        for r, c in self.coach.decide(view).items():  # the rules coach (its every-step decisions, kept as programs)
            if c is None:
                continue
            if c.get("type") == "kick":
                st = rob[r]
                pos, yaw = np.asarray(st["xy"], float), float(st["yaw"])
                u = b - pos if float(np.hypot(*(b - pos))) > 0.15 else _unit(yaw)
                u = u / max(float(np.hypot(*u)), 1e-6)
                if abs(_wrap(math.atan2(u[1], u[0]) - yaw)) > 0.5:
                    u = _unit(yaw)
                self.macro[r] = dict(k0=w.k, u=u, power=float(c.get("power", 1.0)))
                self.prog[r] = dict(type="stand")
            else:
                self.prog[r] = c
        op = open_play(w, team)
        out = {}
        for r in mine:
            st = rob[r]
            pos, yaw = np.asarray(st["xy"], float), float(st["yaw"])
            if st["bench"] or st["fallen"]:
                self.macro.pop(r, None)
                out[r] = None
                continue
            if w.state == "set" or w.inplace.get(r) is not None:
                self.macro.pop(r, None)
                out[r] = "hold"                       # stand still (motion in set, in-place penalty): the stance
                continue
            c = None
            if op and self.skills is not None and r in self.order:
                sk = SKILLS[self.skills[self.order.index(r)]]
                if sk != "coach":
                    self.macro.pop(r, None)
                    c = self._skill(sk, pos, yaw, b, opps)
            if c is None and r in self.macro:
                c = self._macro(w, r, pos, yaw, b, opps)
            if c is None:
                p = self.prog[r]
                if p.get("type") == "walk":
                    v = np.asarray(p["v"], float)
                    c = np.array([np.clip(v[0], *VMAX["vx"]), np.clip(v[1], *VMAX["vy"]), np.clip(v[2], *VMAX["wz"])])
                else:
                    c = np.zeros(3)
            out[r] = c
        return out

    # ------------------------------------------------------------------ the joint level
    def decide(self, w, robots=None):
        tr = w.truth(self.team)
        if self.policy is not None and (self.skills is None or w.k % DECIDE_EVERY == 0):
            self._update_order(tr, w.k)
            self.obs = plan_obs(w, self.team, tr, self.order, self.skills)
            self.skills = list(self.policy(self.obs))
        elif self.skills is not None and w.k % DECIDE_EVERY == 0:
            self._update_order(tr, w.k)
        cmds = self.commands(w, tr)
        self.cmd = cmds
        d = w.d
        out = {}
        for r, c in cmds.items():
            down = c is None or w.fallen[r] is not None or w.penalty[r] is not None or w.on_bench(r) or \
                (w.held.get(r) is not None and w.held[r] > w.k)
            if down:
                self.was_down[r] = True
                continue
            if isinstance(c, str):                    # "hold" (set, in-place penalty): the gait's standing mode
                c = np.zeros(3)
            if self.was_down[r]:                      # stood up or placed: the gait starts afresh
                self.phase[r], self.act[r], self.was_down[r] = 0.0, np.zeros(12), False
            rb = w.rob[r]
            q = d.qpos[rb.rq + 3:rb.rq + 7]
            g = _rot_inv(q, np.array([0.0, 0.0, -1.0]))
            wb = d.qvel[rb.rv + 3:rb.rv + 6]
            c = np.asarray(c, float)
            moving = float(np.abs(c).sum()) > 0.1         # standing: a zero command, the clock frozen and read as 0
            if not moving:
                c = np.zeros(3)
            ph = 2 * math.pi * self.phase[r]
            clk = [math.sin(ph), math.cos(ph)] if moving else [0.0, 0.0]
            obs = np.concatenate([g, 0.25 * wb, c, d.qpos[rb.jq] - STANCE, 0.05 * d.qvel[rb.jv], self.act[r], clk])
            a = np.clip(self.gait(obs), -1.0, 1.0)
            self.act[r] = a
            if moving:
                self.phase[r] = math.fmod(self.phase[r] + self.gait.hz * S.CONTROL_DT, 1.0)
            out[r] = dict(type="joints", q=[float(x) for x in STANCE + self.gait.scale * a])
        return out
