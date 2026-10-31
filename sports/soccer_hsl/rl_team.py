"""A learned team plan for soccer_hsl (3 v 3; screening, not an official level): every 0.2 s of open play a small
policy picks one skill for each of the two field robots (in role order: lead = the field robot that plays the ball,
other), on top of the platform's own skills (soccer-rc-9: the skill layer's walk and kick; the plan was trained on soccer-rc-8's walking policy and rl_kick.py v2) and
the truth reference's rule handling (coach.Coach "reference": ready / set positions, the goalkeeper, kick-offs, free
kicks, penalties, the shoot-out, the game-stuck back-off). The question it answers (Chi 10-26): does learned play find
spacing and quick passing that beats every robot chasing the ball?

  skills  chase       the reference's striker: behind the ball on the line to the goal, the in-walk kick at it
          pass_slow   the same, aimed at the other field robot (its position + 0.3 s of its motion), 1.5 m/s; with
                      the ball already in the kick's zone and the teammate within 0.6 rad of the heading, the kick
                      at once (the learned kick aligns itself: a quick release)
          pass_mid    2.5 m/s (rolls about 3 m on the 0.30 m/s^2 turf)
          pass_fast   3.5 m/s (about 6.5 m)
          spread_L    1 m ahead of the ball, 2.5 m to its left (team frame, + y), facing the ball
          spread_R    the same to its right
          support     between the ball and the own goal (the reference's support role)
          receive     stand where it is, facing the ball (a pass is coming)

The policy reads the true state (World.truth: the ball, every robot), like the truth reference: the World / truth tier,
one tier above the official levels' camera view (an asymmetry to state wherever it is used). Inference: a tanh MLP in
NumPy float64, greedy (argmax): deterministic.
"""
from __future__ import annotations

import math
import os

import numpy as np

import soccer as S
import coach as C

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "rl", "team")
SKILLS = ("chase", "pass_slow", "pass_mid", "pass_fast", "spread_L", "spread_R", "support", "receive")
K = len(SKILLS)
PASS_SPEED = {"pass_slow": 1.5, "pass_mid": 2.5, "pass_fast": 3.5}   # m/s off the foot (soccer-rc-8: kick `speed`)
PASS_POWER = {k: round((v - S.KICK_SPEED["min"]) / (S.KICK_SPEED["max"] - S.KICK_SPEED["min"]) * 0.998, 4)
              for k, v in PASS_SPEED.items()}                       # the same as power (below 1: no strong kick)
QUICK = dict(ahead=(0.15, 1.0), side=0.45, aim=0.6)   # quick release: the ball in the kick's zone, the target within the aim
DEFAULT_SKILLS = (SKILLS.index("chase"), SKILLS.index("chase"))   # the all-chase reference
DECIDE_EVERY = 10                                                 # control steps between decisions (0.2 s)
SPREAD = dict(ahead=1.0, side=2.5)
LEAD_HYST = 0.4                                                   # m: the lead changes when another is this much nearer
ROB_F = 7
OBS_DIM = 4 + 3 * ROB_F + 4 + 3 * 6 + 2 * K + 3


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


def field_robots(team):
    gk = S.TEAM_ROBOTS[team][S.GOALKEEPER - 1] if S.GOALKEEPER else None
    return gk, [r for r in S.TEAM_ROBOTS[team] if r != gk]


def plan_obs(w, team, tr, order, skills):
    """the policy's input (team frame): the ball, own robots (keeper, lead, other), the field robots relative to the
    ball, the opponents (nearest the ball first), the last skills, the game"""
    ball, bv = np.asarray(tr["ball"], float), np.asarray(tr["ball_v"], float)
    o = [ball[0] / S.HALF_L, ball[1] / S.HALF_W, bv[0] / 3, bv[1] / 3]

    def robot(r):
        st = tr["robots"][r]
        p = np.asarray(st["xy"], float)
        return [p[0] / S.HALF_L, p[1] / S.HALF_W, math.cos(st["yaw"]), math.sin(st["yaw"]), float(st["fallen"]),
                float(st["bench"]), float(st["kicking"])]
    gk, _ = field_robots(team)
    for r in [gk] + list(order):
        o += robot(r)
    for r in order:
        p = np.asarray(tr["robots"][r]["xy"], float)
        o += [(p[0] - ball[0]) / 3, (p[1] - ball[1]) / 3]
    opps = [r for r in S.ROBOTS if r[0] != team]
    opps.sort(key=lambda r: (float(np.hypot(*(np.asarray(tr["robots"][r]["xy"], float) - ball))), r))
    for r in opps:
        st = tr["robots"][r]
        p = np.asarray(st["xy"], float)
        o += [(p[0] - ball[0]) / 3, (p[1] - ball[1]) / 3, math.cos(st["yaw"]), math.sin(st["yaw"]),
              float(st["fallen"]), float(st["bench"])]
    oh = np.zeros(2 * K)
    if skills is not None:
        oh[skills[0]] = 1.0
        oh[K + skills[1]] = 1.0
    o += oh.tolist()
    sd = w.score[team] - w.score[S.OTHER[team]]
    o += [float(np.clip(sd, -3, 3)) / 3, min(w.clock() / S.HALF_S, 1.5), 1.0 if w.period == 2 else 0.0]
    return np.asarray(o, float)


class Plan:
    """a trained team plan (rl/team/<version>/plan.npz): obs normalizer + tanh MLP -> 2 x K logits, greedy"""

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

    def __call__(self, obs, mask=None):
        lg = self.logits(obs)
        if mask is not None:
            lg = np.where(mask, lg, -1e9)
        return [int(i) for i in np.argmax(lg, 1)]


PASS_SKILLS = np.array([s.startswith("pass") for s in SKILLS])


class TeamCoach(C.Coach):
    """the truth reference (coach.Coach "reference": all chase, the in-walk kick) with a plan over the field robots'
    skills in open play. policy: callable obs -> [skill lead, skill other] (a Plan), or None: `skills` set from
    outside (training). no_pass: the pass skills replaced by chase (the ablation)."""

    def __init__(self, team, policy=None, level="reference", no_pass=False):
        super().__init__(team, level)
        self.policy, self.no_pass = policy, no_pass
        self.passes = []                          # (k, passer, mate, skill): pass kicks commanded (first command)
        self._pass_cmd = {}

    def reset(self):
        super().reset()
        self.order = None
        self.skills = None
        self._pass_cmd = {}

    def _update_order(self, tr, k):
        _, field = field_robots(self.team)
        ball = np.asarray(tr["ball"], float)
        av = [r for r in field if not tr["robots"][r]["bench"]]
        dist = {r: float(np.hypot(*(np.asarray(tr["robots"][r]["xy"], float) - ball))) for r in field}
        lead = self.order[0] if self.order else None
        best = min(av or field, key=lambda r: (dist[r], r))
        if lead is None or lead not in av or dist[best] + LEAD_HYST < dist[lead]:
            lead = best
        self.order = [lead] + [r for r in field if r != lead]

    def obs(self, w, tr):
        return plan_obs(w, self.team, tr, self.order, self.skills)

    def decide(self, w, robots=None):
        if not open_play(w, self.team):
            self._pass_cmd = {}
            return super().decide(w, robots)
        tr = w.truth(self.team)
        if self.order is None or w.k % DECIDE_EVERY == 0:
            self._update_order(tr, w.k)
            if self.policy is not None:
                mask = None
                if self.no_pass:
                    mask = np.tile(~PASS_SKILLS, (2, 1))
                self.skills = self.policy(self.obs(w, tr), mask) if mask is not None else self.policy(self.obs(w, tr))
        if self.skills is None:
            self.skills = list(DEFAULT_SKILLS)
        base = super().decide(w, robots)          # the reference's commands (the keeper, the rules)
        out = {r: c for r, c in base.items() if r not in self.order}
        rob = tr["robots"]
        ball, bv = np.asarray(tr["ball"], float), np.asarray(tr["ball_v"], float)
        ref = dict(defend_half=True, avoid=None, kickoff_touch=False)
        for r, s in zip(self.order, self.skills):
            name = SKILLS[s]
            if self.no_pass and name.startswith("pass"):
                name = "chase"
            mate = [m for m in self.order if m != r][0]
            st = rob[r]
            if st["bench"] or st["fallen"]:
                continue
            p = np.asarray(st["xy"], float)
            if name.startswith("pass") and (rob[mate]["bench"] or rob[mate]["fallen"]):
                name = "chase"
            if name == "chase":
                role, rref = "striker", {}
            elif name.startswith("pass"):
                mp = np.asarray(rob[mate]["xy"], float)
                prev = self.__dict__.setdefault("_prev_xy", {}).get(mate)
                lead_v = (mp - prev) / (DECIDE_EVERY * S.CONTROL_DT) if prev is not None else np.zeros(2)
                tgt = mp + 0.3 * np.clip(lead_v, -1.0, 1.0)
                role, rref = "striker", dict(aim_point=tgt, pass_power=PASS_POWER[name])
                yaw = float(st["yaw"])
                rel = ball - p
                c_, s_ = math.cos(yaw), math.sin(yaw)
                ahead, side = c_ * rel[0] + s_ * rel[1], -s_ * rel[0] + c_ * rel[1]
                aim = float(S._wrap(math.atan2(tgt[1] - ball[1], tgt[0] - ball[0]) - yaw))
                if QUICK["ahead"][0] < ahead < QUICK["ahead"][1] and abs(side) < QUICK["side"] and \
                        abs(aim) <= QUICK["aim"] and not w.kicking(r):
                    # quick release: the learned kick aligns itself to a ball in its zone, aimed at the teammate
                    cmd = dict(type="kick", style="step", speed=PASS_SPEED[name], aim=round(aim, 4), v=[0.3, 0.0, 0.0])
                    out[r] = cmd
                    if self._pass_cmd.get(r) is None:
                        self._pass_cmd[r] = w.k
                        self.passes.append((w.k, r, mate, name))
                    continue
            elif name in ("spread_L", "spread_R"):
                sgn = 1.0 if name == "spread_L" else -1.0
                y = ball[1] + sgn * SPREAD["side"]
                if abs(y) > S.HALF_W - 0.7:                 # no room on that side: the other side of the ball
                    y = ball[1] - sgn * SPREAD["side"]
                spot = np.array([np.clip(ball[0] + SPREAD["ahead"], -S.HALF_L + 1.0, S.HALF_L - 1.0),
                                 np.clip(y, -S.HALF_W + 0.7, S.HALF_W - 0.7)])
                role, rref = "receive", dict(spot=spot, face=math.atan2(ball[1] - spot[1], ball[0] - spot[0]))
            elif name == "support":
                role, rref = "support", {}
            else:                                           # receive: hold the spot, face the ball
                role, rref = "receive", dict(spot=p, face=math.atan2(ball[1] - p[1], ball[0] - p[0]))
            cmd = self._plan(w, r, self.lv, r, S.TEAM_ROBOTS[self.team], ball, bv, rob, role, {**ref, **rref})
            if cmd is not None and (cmd["type"] == "kick" or cmd != w.prog[r]):
                out[r] = cmd
                if cmd["type"] == "kick" and name.startswith("pass") and not w.kicking(r) and \
                        self._pass_cmd.get(r) is None:
                    self._pass_cmd[r] = w.k
                    self.passes.append((w.k, r, mate, name))
            if not (cmd is not None and cmd["type"] == "kick"):
                self._pass_cmd[r] = None
        if w.k % DECIDE_EVERY == 0:
            self._prev_xy = {m: np.asarray(rob[m]["xy"], float) for m in self.order}
        return out


def load(version):
    return Plan(os.path.join(DIR, version, "plan.npz"))
