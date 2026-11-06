"""Stub scripted teams (WS1) until the real levels (af_coach.py, WS3) land: they read the true state (the world's
truth) and play a plain game so that the world, the referee and the tests have something to run. The world uses them
when af_coach has no `AF_READY = True`.

Offence: the standard formation, a snap after the set second, a hand-off to the back (robot 7 when there is one) or the
quarterback running; the linemen block ahead; a pass to the receiver on level 3 now and then; on 4th down a field goal
in range, else a punt with more than 1 m to go; after a touchdown the kick. Defence: the formation, then everybody
tackles the runner (or walks to a loose ball).
"""
from __future__ import annotations

import math

import numpy as np

CONTROL_DT = 0.02


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class StubCoach:
    def __init__(self, team, level):
        import af_world as F
        self.F = F
        self.team = team
        self.level = int(level)
        self.lv = {"every": 5}
        self.cam_latency = 2
        self.reset()

    def reset(self):
        self.ready_k = None
        self.play_k = None
        self.call = None
        self.n = 0

    def _goto(self, me, yaw, tgt, face=None, vmax=1.4, stop=0.12):
        F = self.F
        rel = np.asarray(tgt, float) - me
        dist = float(np.hypot(*rel))
        if dist < stop:
            want_yaw = yaw if face is None else face
            return {"type": "walk", "v": [0.0, 0.0, round(float(np.clip(1.5 * _wrap(want_yaw - yaw) / 2.0, -1, 1)), 3)]}
        head = math.atan2(rel[1], rel[0])
        c, s = math.cos(yaw), math.sin(yaw)
        sp = min(vmax, 0.4 + dist)
        bx, by = c * rel[0] + s * rel[1], -s * rel[0] + c * rel[1]
        n = max(1e-6, math.hypot(bx, by))
        v = np.array([sp * bx / n, 0.7 * sp * by / n, 2.0 * _wrap((face if (face is not None and dist < 0.6) else head) - yaw)])
        v = np.clip(v, F.WALK_LO_P, F.WALK_HI_P)
        return {"type": "walk", "v": [round(float(x), 4) for x in F.walk_api(v)]}

    def decide(self, w):
        F, team = self.F, self.team
        k = w.k
        if k % self.lv["every"]:
            return {}
        ref = w.referee(team)
        tr = w.truth(team)
        rob = tr["robots"]
        mine = [r for r in F.TEAM_ROBOTS[team] if r in rob]
        out = {}
        ours = ref["possession"] == "us"
        if ref["try_options"]:
            return {mine[0]: {"type": "stand", "try": 1 if self.level < 3 or w.k % 2 else 2}}
        if ref["state"] in ("dead", "ready"):
            self.play_k = None
            los = ref["scrimmage_x"]
            spots = w.formation_spots(team, ours)
            fourth = ref["down"] == 4 and ours
            if fourth and ref["state"] == "ready":
                if "field_goal" in ref["kick_options"]:
                    return {mine[0]: {"type": "stand", "kick": "field_goal"}}
                if "punt" in ref["kick_options"] and ref["distance_m"] > 1.0:
                    return {mine[0]: {"type": "stand", "kick": "punt"}}
            settled = True
            for (dx, y, yaw), r in zip(spots, mine):
                o = rob[r]
                if o["fallen"] or o["injured"]:
                    continue
                tgt = (los + dx, y) if ours else (los - dx, -y)
                face = 0.0 if ours else math.pi
                me = np.asarray(o["xy"], float)
                if float(np.hypot(*(me - tgt))) > 0.12 or abs(_wrap(face - o["yaw"])) > 0.25:
                    settled = False
                cmd = self._goto(me, o["yaw"], tgt, face=face)
                if float(np.hypot(*(me - tgt))) < 0.25 and ref["state"] == "ready":
                    cmd = {"type": "stand"}
                out[r] = cmd
            if ref["state"] == "ready" and ours:
                if self.ready_k is None:
                    self.ready_k = k
                pc = ref["play_clock_s"] or 0.0
                if pc < 18.0 or (settled and (k - self.ready_k) * CONTROL_DT > 4.0):
                    if self.ready_k is not None and (k - self.ready_k) * CONTROL_DT > 2.0:
                        out = {r: {"type": "stand"} for r in mine}
                        if (k - self.ready_k) * CONTROL_DT > 3.5 or pc < 12.0:
                            out[mine[0]] = {"type": "snap", "to": 2}
            else:
                self.ready_k = None
            return out
        self.ready_k = None
        if ref["state"] != "play":
            return {}
        if self.play_k is None:
            self.play_k = k
            self.n += 1
            self.call = "pass" if self.level >= 3 and self.n % 3 == 0 else ("handoff" if len(mine) >= 7 and self.n % 2
                                                                            else "qb_run")
        holder = tr["holder"]
        ball = np.asarray(tr["ball"], float)
        for r in mine:
            o = rob[r]
            if o["fallen"] or o["injured"]:
                continue
            me = np.asarray(o["xy"], float)
            if holder == r:
                if r == mine[1] and self.call == "handoff" and len(mine) >= 7 and \
                        float(np.hypot(*(me - np.asarray(rob[mine[6]]["xy"])))) < 0.9 and me[0] < ref["scrimmage_x"]:
                    out[r] = {"type": "handoff", "to": 7}
                    continue
                if r == mine[1] and self.call == "pass" and (k - self.play_k) * CONTROL_DT > 1.5 and len(mine) >= 8:
                    wr = np.asarray(rob[mine[7]]["xy"], float)
                    out[r] = {"type": "throw", "to": [round(float(wr[0] + 0.6), 3), round(float(wr[1]), 3)]}
                    continue
                opp = [np.asarray(rob[x]["xy"], float) for x in rob if x[0] != team and not rob[x]["fallen"]]
                tgt = me + np.array([3.0, 0.0])
                if opp:
                    near = min(opp, key=lambda p: float(np.hypot(*(p - me))))
                    if float(np.hypot(*(near - me))) < 2.0:
                        tgt = tgt + np.array([0.0, 1.5 if near[1] < me[1] else -1.5])
                out[r] = self._goto(me, o["yaw"], tgt, vmax=1.8)
                continue
            if holder is not None and holder[0] == team:              # our ball: block ahead of the runner
                hp = np.asarray(rob[holder]["xy"], float)
                if r == mine[1] or (len(mine) >= 7 and r == mine[6] and self.call == "handoff" and
                                    (k - self.play_k) * CONTROL_DT < 2.0):
                    out[r] = self._goto(me, o["yaw"], (hp[0] - 0.3, hp[1] + (0.5 if r == mine[6] else -0.6)))
                    continue
                if len(mine) >= 8 and r == mine[7]:
                    out[r] = self._goto(me, o["yaw"], (me[0] + 2.0, me[1]), vmax=1.6)
                    continue
                opp = [(x, np.asarray(rob[x]["xy"], float)) for x in rob if x[0] != team and not rob[x]["fallen"]]
                if opp:
                    _, p = min(opp, key=lambda q: float(np.hypot(*(q[1] - hp))) + 0.5 * float(np.hypot(*(q[1] - me))))
                    rel = p - me
                    out[r] = {"type": "block", "v": self._goto(me, o["yaw"], p, vmax=1.0)["v"]} \
                        if float(np.hypot(*rel)) < 2.5 else self._goto(me, o["yaw"], p)
                continue
            if holder is not None:                                     # their ball: tackle the runner
                hp = np.asarray(rob[holder]["xy"], float)
                out[r] = {"type": "tackle", "to": [round(float(hp[0]), 3), round(float(hp[1]), 3)],
                          "tv": [round(float(x), 3) for x in rob[holder]["v"]]}
                continue
            out[r] = self._goto(me, o["yaw"], ball, vmax=1.6, stop=0.0)  # a ball in the air or loose
        return out


def make_coach(team, level):
    return StubCoach(team, level)
