"""The scripted teams of tackle football (amfootball, 8 v 8): the official opponent levels L1-L3 of the `match`
format (a platform seat's program, core 0.5.6) and the practice player's base. The decisions are the playbook's
(af_playbook.py); this module adds what a level sees (CamView, as sports/flagfootball coach.CamView): its own robots
exactly (the coach formats' exact self-localisation), the referee's information (af_world.World.referee), and the ball
and the opponents only where its
robots' head cameras would show them: within the cameras' horizontal field of view (CAM["hfov"] around each upright
robot's heading) and range, with a seeded detection rate and range-proportional noise, CAM["latency_steps"] old (the
players' camera latency, counted in whole decision periods: the view is fed once per decision, as the platform seat's
snapshots come). Who holds the ball is known for its own robots; an opponent runner when the coach sees it (and while
it is still tracked).
"""
from __future__ import annotations

import copy
import math
from collections import deque

import numpy as np

from af_playbook import CONTROL_DT, LEVELS, Playbook, _wrap  # noqa: F401

AF_READY = True                       # af_world: the real levels (not af_stub's)

CAM = dict(hfov=math.radians(96.0), near=0.15, far=10.0, noise=0.015, p_near=0.97, p_far=0.85, far_from=6.0,
           latency_steps=2, opp_memory_s=4.0)   # amfootball: 4 s (1.5 in flagfootball): a coach remembers the
                                                 # opponents standing beside / behind its robots before the snap


class CamView:
    """The ball and the opponents as a team's head cameras give them (module text)."""

    def __init__(self, team, seed, latency_steps=None, every=1, key=None):
        self.team = team
        self.rng = np.random.default_rng([int(seed), 4243, ord(key or team)])   # key: the role (SEATVAR), else the team
        self.latency = int(CAM["latency_steps"] if latency_steps is None else latency_steps)
        # the view is fed once per decision (every `every` control steps: in the world and in the platform seat
        # alike, whose snapshots come every `every` steps), so the latency is counted in whole decision periods
        # (rounded): the players' 2-step (40 ms) camera latency is below the 100-200 ms decision period
        self.q = deque(maxlen=int(round(self.latency / max(1, int(every)))) + 1)
        self.reset()

    def reset(self):
        self.q.clear()
        self.ball, self.ball_k, self.ball_z, self.ball_v, self.ball_vz = None, None, 0.0, np.zeros(2), 0.0
        self.opps = {}
        self.opp_holder = None

    def _sees(self, cams, p):
        best = None
        for xy, yaw in cams:
            rel = np.asarray(p, float) - xy
            d = float(np.hypot(*rel))
            fwd = rel[0] * math.cos(yaw) + rel[1] * math.sin(yaw)
            bearing = _wrap(math.atan2(rel[1], rel[0]) - yaw)
            if fwd < CAM["near"] or d > CAM["far"] or abs(bearing) > CAM["hfov"] / 2:
                continue
            best = d if best is None else min(best, d)
        if best is None:
            return None
        pr = CAM["p_near"] if best < CAM["far_from"] else CAM["p_far"]
        return best if self.rng.random() < pr else None

    def __call__(self, k, tr):
        self.q.append((k, tr))
        full = len(self.q) == self.q.maxlen
        _, old = self.q[0] if full else (None, None)
        robots = {}
        if full:
            rob = old["robots"]
            mine = [r for r in rob if r[0] == self.team]
            cams = [(np.asarray(rob[r]["xy"], float), float(rob[r]["yaw"])) for r in mine
                    if not rob[r]["fallen"] and not rob[r]["injured"]]
            holder = old["holder"]
            own_hold = holder is not None and holder[0] == self.team
            if own_hold:
                bp = np.asarray(tr["robots"][holder]["xy"], float)
                self.ball, self.ball_k, self.ball_z, self.ball_v = bp, k, 0.6, np.zeros(2)
            else:
                d = self._sees(cams, old["ball"])
                if d is not None:
                    nb = np.asarray(old["ball"], float) + self.rng.normal(0.0, CAM["noise"] * d, 2)
                    self.ball, self.ball_k = nb, k
                    self.ball_z, self.ball_v, self.ball_vz = float(old["ball_z"]), np.asarray(old["ball_v"], float), \
                        float(old["ball_vz"])
            for o in rob:
                if o[0] == self.team:
                    continue
                od = None if rob[o]["injured"] else self._sees(cams, rob[o]["xy"])
                if od is not None:
                    self.opps[o] = (np.asarray(rob[o]["xy"], float) + self.rng.normal(0.0, CAM["noise"] * od, 2),
                                    float(rob[o]["yaw"]), np.asarray(rob[o]["v"], float), k)
                    if holder == o:
                        self.opp_holder = (o, k)
            if holder is None or holder[0] == self.team:
                self.opp_holder = None
        for r, v in tr["robots"].items():
            if r[0] == self.team:
                robots[r] = v
                continue
            seen = self.opps.get(r)
            if seen is None or (k - seen[3]) * CONTROL_DT > CAM["opp_memory_s"]:
                continue
            robots[r] = dict(v, xy=seen[0], yaw=seen[1], v=seen[2])
        hold = tr["holder"] if tr["holder"] is not None and tr["holder"][0] == self.team else (
            self.opp_holder[0] if self.opp_holder and self.opp_holder[0] in robots else None)   # a runner no longer
                                                                                              # tracked: unknown
        ball = None if self.ball is None or (k - self.ball_k) * CONTROL_DT > 2.0 else self.ball.copy()
        return dict(tr, ball=ball, ball_z=self.ball_z, ball_v=self.ball_v.copy(), ball_vz=self.ball_vz, robots=robots,
                    holder=hold)



class Coach(Playbook):
    """A scripted level: the playbook on what its cameras would show (CamView, fed at each decision)."""

    def reset(self):
        super().reset()
        self.view = None

    def perceive(self, w):
        if self.view is None:
            self.view = CamView(self.team, w.seed, self.cam_latency, self.lv["every"], key=self.rng_team)
        return self.view(w.k, w.truth(self.team))


def make_coach(team, level, role=None):
    """role (SEATVAR, the match format's seat-B variant): the letter that keys the coach's random streams (its camera
    model, its play calls): the opponent's role "B" on either team, so that the variant draws what rc4 draws"""
    c = Coach(team, level)
    if role:
        c.rng_team = role
    return c


# ---------------------------------------------------------------- the platform seat (core 0.5.6)
def snapshot(w, team):
    """World w's snapshot for the coach of `team` at step w.k (plain data)."""
    return {"k": int(w.k), "seed": int(w.seed), "resets": int(w.coach_resets), "truth": copy.deepcopy(w.truth(team)),
            "ref": w.referee(team)}


class WorldView:
    def __init__(self, snap, team):
        self._snap, self._team = snap, team
        self.k, self.seed = snap["k"], snap["seed"]

    def truth(self, team):
        if team != self._team:
            raise ValueError("a coach reads its own team's frame only")
        return copy.deepcopy(self._snap["truth"])

    def referee(self, team):
        return dict(self._snap["ref"])


class CoachProgram:
    def __init__(self, team, level, cam_latency=None, role=None):
        self.team = team
        self.coach = make_coach(team, level, role)
        if cam_latency is not None:
            self.coach.cam_latency = cam_latency
        self.resets = 0

    def decide(self, job):
        snap = job["obs"]
        if snap["resets"] != self.resets:
            self.coach.reset()
            self.resets = snap["resets"]
        w = WorldView(snap, self.team)
        got = self.coach.decide(w)
        return {"commands": [{"robot": r, "cmd": c} for r, c in got.items() if c is not None]}
