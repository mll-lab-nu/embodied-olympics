"""A kinematic arena for the scripted levels' logic (WS3 tests; no MuJoCo): point robots that follow the high-level
commands of INTERFACES §3 with a first-order velocity lag, and a small referee with the amfootball rules the playbook
reads (downs and the line to gain, the snap and its fouls, hand-offs, passes, tackles by contact, forward progress,
declared kicks, tries, kickoffs, two halves). It is not the world: contact outcomes are drawn from fixed rates. It
exists so that the playbook's decisions can be run end to end in seconds (a crash, a stalled formation, a missing
declaration show up here first) and so that a logic-level ladder can be read before the physical one.

    g = Arena(seed, {"A": coach_a, "B": coach_b}); g.run(half_s=120); g.score, g.events
"""
from __future__ import annotations

import math

import numpy as np

import afconst as FC

N = int(FC.TEAM_SIZE)
HALF_L, HALF_W, YD = float(FC.HALF_L), float(FC.HALF_W), float(FC.YD)
TO_GAIN = float(getattr(FC, "TO_GAIN", 10 * YD))
FG_RANGE = float(getattr(FC, "FG_RANGE", HALF_L - 25 * YD))
KICKOFF_START = float(getattr(FC, "KICKOFF_START", -HALF_L + 25 * YD))
PUNT_NET = float(getattr(FC, "PUNT_NET", 40 * YD))
PUNT_MIN = float(getattr(FC, "PUNT_MIN", -HALF_L + 20 * YD))
TRY2 = 2 * YD
DT = 0.02
TEAMS = ("A", "B")
OTHER = {"A": "B", "B": "A"}
R_BODY = 0.22                    # two trunks closer than 2 R_BODY touch
SPOT_S, PLAY_CLOCK_S = 3.0, 25.0
NEUTRAL = float(getattr(FC, "NEUTRAL", 0.265))
SET_WIN_S = 0.24                 # the false start: no 0.24 s window over 0.3 m/s in the last second (af_referee)


def to_team(t, xy):
    xy = np.asarray(xy, float)
    return xy.copy() if t == "A" else -xy


def yaw_team(t, yaw):
    return yaw if t == "A" else (yaw + math.pi + math.pi) % (2 * math.pi) - math.pi


def phys(v):
    hi, lo = FC.WALK_HI, FC.WALK_LO
    return np.array([v[i] * (hi[i] if v[i] >= 0 else -lo[i]) for i in range(3)])


class View:
    def __init__(self, g):
        self.g = g
        self.k, self.seed = g.k, g.seed

    def truth(self, team):
        return self.g.truth(team)

    def referee(self, team):
        return self.g.referee(team)


PLAY_MAX_S = 45.0                       # af_referee.PLAY_MAX_S: a play still running after this is dead (the runner's
                                        # spot; a hand-off that never comes: the world's referee ends it there too)


class Arena:
    def __init__(self, seed, coaches, half_s=600.0, p_tackle=0.75, p_fall_hit=0.5):
        self.seed = int(seed)
        self.rng = np.random.default_rng([self.seed, 77])
        self.coaches = coaches
        self.half_s = float(half_s)
        self.p_tackle, self.p_fall_hit = p_tackle, p_fall_hit
        self.names = [f"{t}{i}" for t in TEAMS for i in range(1, N + 1)]
        self.xy = {r: np.zeros(2) for r in self.names}
        self.yaw = {r: 0.0 for r in self.names}
        self.vel = {r: np.zeros(2) for r in self.names}
        self.wz = {r: 0.0 for r in self.names}
        self.cmd = {r: {"type": "stand"} for r in self.names}
        self.fallen = {r: None for r in self.names}
        self.hist = {r: [] for r in self.names}
        self.k = 0
        self.score = {"A": 0, "B": 0}
        self.events = []
        self.stats = {t: dict(plays=0, run=0, pass_=0, comp=0, yards=0.0, tackles=0, fumbles=0, fouls=0, punts=0,
                              fgs=0, tds=0, firsts=0, sacks=0, ints=0) for t in TEAMS}
        self.period, self.clock = 1, 0.0
        self.done = False
        self.holder = None
        self.ball = np.zeros(3)
        self.ball_state = "dead"
        self.air = None
        self.try_pts = None
        self.try_opts = None
        self.offense = "A" if self.seed % 2 else "B"
        self._kickoff(self.offense)

    # ---------------------------------------------------------------- placement and series
    def _place_team(self, team, los_t, defence):
        for i in range(1, N + 1):
            r = f"{team}{i}"
            x_t = los_t - 2.0 - 0.3 * (i % 3) if not defence else los_t - 2.0 - 0.4 * (i % 3)
            y_t = (i - (N + 1) / 2) * 1.2
            xy_t = np.array([x_t, y_t])
            self.xy[r] = to_team(team, xy_t)
            self.yaw[r] = yaw_team(team, 0.0)
            self.vel[r] = np.zeros(2)
            self.fallen[r] = None
            self.hist[r] = []

    def _series(self, team, los_t):
        self.offense = team
        self.los = float(los_t)
        self.down = 1
        self.to_gain = min(self.los + TO_GAIN, HALF_L)
        self._dead_spot(self.los, 0.0)

    def _kickoff(self, receiving):
        self._series(receiving, KICKOFF_START)
        self._place_team(receiving, self.los, False)
        self._place_team(OTHER[receiving], -self.los, True)
        self.event("kickoff", team=OTHER[receiving], receiver_los=round(self.los, 2))
        self.ready_k = self.k + int(8.0 / DT)

    def _dead_spot(self, x_t, y_t):
        self.state = "dead"
        self.ball_state = "dead"
        self.holder = None
        self.air = None
        self.spot = np.array([x_t, float(np.clip(y_t, -HALF_W + 2.0, HALF_W - 2.0))])
        self.ready_k = self.k + int(SPOT_S / DT)
        self.dead_k = self.k

    def event(self, ev, **kw):
        self.events.append(dict(k=self.k, ev=ev, period=self.period, clock=round(self.clock, 1), **kw))

    # ---------------------------------------------------------------- what the teams see
    def referee(self, team):
        off = self.offense
        sgn = 1.0 if team == off else -1.0
        los_t = self.los * sgn
        tg = self.to_gain * sgn
        pc = None
        if self.state == "ready":
            pc = round(max(0.0, PLAY_CLOCK_S - (self.k - self.ready_k0) * DT), 2)
        spot = None
        if self.state in ("dead", "ready"):
            s = self.spot * sgn
            spot = [round(float(s[0]), 3), round(float(s[1]), 3)]
        kick_opts = []
        if self.state == "ready" and team == off and self.try_pts is None and not self.try_opts:
            kick_opts = ["punt"] + (["field_goal"] if self.los >= FG_RANGE - 1e-9 else [])
        return dict(score={"us": self.score[team], "them": self.score[OTHER[team]]}, period=self.period,
                    clock_s=round(self.clock, 2), clock_left_s=round(max(0.0, self.half_s - self.clock), 2),
                    state=self.state, possession="us" if off == team else "them", down=self.down,
                    scrimmage_x=round(los_t, 3), to_gain_x=round(tg, 3), distance_m=round(self.to_gain - self.los, 3),
                    goal_to_go=self.to_gain >= HALF_L - 1e-9, play_clock_s=pc, ball_spot=spot,
                    try_points=self.try_pts, try_locked=self.try_pts is not None and not self.try_opts,
                    try_options=list(self.try_opts or []) if team == off else [], kick_options=kick_opts,
                    overtime=None, injured=[])

    def truth(self, team):
        rob = {}
        for r in self.names:
            rob[r] = dict(xy=to_team(team, self.xy[r]), yaw=yaw_team(team, self.yaw[r]), v=to_team(team, self.vel[r]),
                          fallen=self.fallen[r] is not None, injured=False)
        b = self.ball
        bv = self.air["v"] if self.air else np.zeros(3)
        return dict(ball=to_team(team, b[:2]), ball_z=float(b[2]), ball_v=to_team(team, bv[:2]), ball_vz=float(bv[2]),
                    ball_state=self.ball_state, holder=self.holder, k=self.k, robots=rob)

    # ---------------------------------------------------------------- the step
    def _tx(self, r):
        return float(to_team(self.offense, self.xy[r])[0])

    def step(self):
        v = View(self)
        for t, c in self.coaches.items():
            for r, cmd in (c.decide(v) or {}).items():
                if cmd is not None:
                    self._command(r, cmd)
        self._move()
        self.k += 1
        if self.state == "play" or (self.state != "play" and self.period in (1, 2)):
            self.clock += DT
        self._ref()

    def _command(self, r, cmd):
        t = cmd.get("type")
        if cmd.get("try") in (1, 2) and self.try_opts and r[0] == self.offense:
            self._choose_try(int(cmd["try"]))
        if cmd.get("kick") and self.state == "ready" and r[0] == self.offense and self.try_pts is None:
            return self._kick(cmd["kick"])
        if t == "snap":
            return self._snap(r, int(cmd["to"]))
        if t == "handoff":
            return self._handoff(r, int(cmd["to"]))
        if t == "throw":
            if self.holder == r and self.state == "play" and self.cmd[r].get("type") != "throw":
                self.cmd[r] = dict(cmd, k0=self.k)
            return
        if self.cmd[r].get("type") == "throw" and self.holder == r:
            return
        self.cmd[r] = cmd

    def _move(self):
        for r in self.names:
            if self.fallen[r] is not None:
                self.vel[r] *= 0.5
                if self.k - self.fallen[r] > int(3.0 / DT):
                    self.fallen[r] = None
                    self.event("get_up", robot=r)
                continue
            c = self.cmd[r]
            t = c.get("type")
            want, wz = np.zeros(2), 0.0
            yaw = self.yaw[r]
            if t in ("walk", "block"):
                p = phys(c["v"])
                cs, sn = math.cos(yaw), math.sin(yaw)
                want = np.array([cs * p[0] - sn * p[1], sn * p[0] + cs * p[1]])
                wz = p[2]
                if t == "block":
                    want = want * 0.8
            elif t == "tackle":
                tgt = to_team(r[0], c["to"])
                e = tgt - self.xy[r]
                d = float(np.hypot(*e))
                sp = 0.8 if d < 1.2 else 1.4
                want = e / max(d, 1e-6) * sp
                wz = float(np.clip(2.0 * ((math.atan2(e[1], e[0]) - yaw + math.pi) % (2 * math.pi) - math.pi), -2, 2))
            elif t == "throw":
                if (self.k - c["k0"]) * DT >= 0.4 and self.holder == r:
                    self._release(r, to_team(r[0], c["to"]))
                    self.cmd[r] = {"type": "stand"}
            sp = float(np.hypot(*want))
            if sp > 1.6:
                want = want / sp * 1.6
            a = 1.0 - math.exp(-DT / 0.3)
            self.vel[r] = self.vel[r] + a * (want - self.vel[r])
            self.wz[r] = self.wz[r] + a * (wz - self.wz[r])
            self.xy[r] = self.xy[r] + self.vel[r] * DT
            self.yaw[r] = (self.yaw[r] + self.wz[r] * DT + math.pi) % (2 * math.pi) - math.pi
        # contacts: push apart; a fast walk into a robot may fall the walker
        names = self.names
        self.touch = {r: set() for r in names}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                e = self.xy[b] - self.xy[a]
                d = float(np.hypot(*e))
                if d < 2 * R_BODY:
                    u = e / max(d, 1e-6)
                    push = (2 * R_BODY - d) / 2
                    self.xy[a] -= u * push
                    self.xy[b] += u * push
                    if a[0] != b[0]:
                        self.touch[a].add(b)
                        self.touch[b].add(a)
                    close = float((self.vel[a] - self.vel[b]) @ u)
                    if close > 1.0 and self.fallen[a] is None and self.fallen[b] is None:
                        mover = a if float(np.hypot(*self.vel[a])) > float(np.hypot(*self.vel[b])) else b
                        if mover != self.holder and self.rng.random() < self.p_fall_hit * DT * 25:
                            self.fallen[mover] = self.k
                            self.event("fall", robot=mover)
        for r in names:
            self.hist[r].append((self._tx(r), float(to_team(self.offense, self.xy[r])[1])))
            if len(self.hist[r]) > 60:
                self.hist[r].pop(0)
        if self.holder is not None and self.ball_state == "held":
            self.ball = np.array([*self.xy[self.holder], 0.6])

    # ---------------------------------------------------------------- ball actions
    def _mate(self, r, n):
        m = f"{r[0]}{int(n)}"
        return m if m in self.xy and m != r else None

    def _snap(self, r, n):
        if self.state != "ready" or r[0] != self.offense:
            return
        q = self._mate(r, n)
        if q is None:
            return
        spot = self.spot
        if np.hypot(*(to_team(self.offense, self.xy[r]) - spot)) > 0.6 or self._tx(q) >= self.los or \
                np.hypot(*(to_team(self.offense, self.xy[q]) - spot)) > 2.0:
            self.event("snap_refused", team=self.offense)
            return
        off, dfn = self.offense, OTHER[self.offense]
        lim = NEUTRAL / 2 + 0.2 - 0.12                   # as af_referee: a trunk this far behind / beyond the line
        for x in self.names:                             # (fallen robots too)
            if x[0] == off:
                if self._tx(x) > self.los - lim:
                    return self._foul(off, "offside", x)
                h, m = self.hist[x][-50:], int(round(SET_WIN_S / DT))
                if self.fallen[x] is None and any(np.hypot(h[i][0] - h[i - m][0], h[i][1] - h[i - m][1]) >
                                                  0.3 * SET_WIN_S for i in range(m, len(h))):
                    return self._foul(off, "false_start", x)
            if x[0] == dfn and self._tx(x) < self.los + lim:
                return self._foul(dfn, "offside", x)
        on_line = sum(1 for x in self.names if x[0] == off and self.los - lim - 1.0 <= self._tx(x) <= self.los)
        if on_line < N - 3:
            return self._foul(off, "illegal_formation", None)
        self.state = "play"
        self.play = dict(k0=self.k, qb=q, handed=False, passed=False, los=self.los, turnover=False)
        self.holder = q
        self.ball_state = "held"
        self.stats[off]["plays"] += 1
        self.event("snap", team=off, robot=r, to=q, down=self.down, los=round(self.los, 2),
                   to_gain=round(self.to_gain, 2))

    def _handoff(self, r, n):
        if self.state != "play" or self.holder != r:
            return
        m = self._mate(r, n)
        if m is None or np.hypot(*(self.xy[r] - self.xy[m])) > 1.0 or self._tx(m) >= self.los or \
                self._tx(r) >= self.los:
            return
        self.holder = m
        self.play["handed"] = True
        self.stats[r[0]]["run"] += 1
        self.event("handoff", robot=r, to=m)

    def _release(self, r, aim):
        p0 = self.xy[r].copy()
        aim = np.asarray(aim, float) + self.rng.normal(0.0, 0.12, 2)
        d = float(np.hypot(*(aim - p0)))
        tt = 0.25 + d / 4.0
        self.air = dict(k0=self.k, land_k=self.k + int(tt / DT), aim=aim, p0=p0, v=np.array([*((aim - p0) / tt), 0.0]),
                        thrower=r, fwd=bool(float(to_team(r[0], aim)[0]) > float(to_team(r[0], p0)[0])))
        self.holder = None
        self.ball_state = "air"
        self.ball = np.array([*p0, 1.0])
        if self.air["fwd"]:
            if self.play["passed"] or self._tx(r) > self.los:
                return self._foul(r[0], "illegal_forward_pass", r)
            self.play["passed"] = True
        self.stats[r[0]]["pass_"] += 1
        self.event("pass", robot=r, team=r[0])

    def _choose_try(self, pts):
        self.try_opts = None
        self.try_pts = pts
        if pts == 1:
            self.score[self.offense] += 1
            self.event("try_kick", team=self.offense, good=True)
            self._after_score(self.offense)
        else:
            self.los = HALF_L - TRY2
            self.to_gain = HALF_L
            self.down = 4
            self._dead_spot(self.los, 0.0)
            self.ready_k = self.k + int(1.0 / DT)

    def _kick(self, kind):
        team = self.offense
        if kind == "field_goal" and self.los >= FG_RANGE - 1e-9:
            self.score[team] += 3
            self.stats[team]["fgs"] += 1
            self.event("field_goal", team=team, good=True)
            return self._after_score(team)
        if kind == "punt":
            to = max(PUNT_MIN, -(self.los + PUNT_NET))
            self.stats[team]["punts"] += 1
            self.event("punt", team=team, from_x=round(self.los, 2), to_x=round(to, 2))
            self._series(OTHER[team], to)
            self._place_team(OTHER[team], to, False)
            self._place_team(team, -to, True)
            self.ready_k = self.k + int(6.0 / DT)

    def _after_score(self, team):
        self.try_pts = None
        self.try_opts = None
        self._kickoff(OTHER[team])

    def _foul(self, team, why, robot):
        self.stats[team]["fouls"] += 1
        self.event("foul", team=team, why=why, robot=robot)
        pen = 5 * YD if team == self.offense else -5 * YD
        if self.try_pts is not None:
            self._dead_spot(self.los, 0.0)
            return
        self.los = float(np.clip(self.los - pen, -HALF_L + 0.5, HALF_L - 0.5))
        if self.los >= self.to_gain:
            self.down, self.to_gain = 1, min(self.los + TO_GAIN, HALF_L)
        self._dead_spot(self.los, 0.0)

    # ---------------------------------------------------------------- the referee
    def _ref(self):
        if self.done:
            return
        if self.clock >= self.half_s and self.state != "play":
            if self.period == 1:
                self.period, self.clock = 2, 0.0
                self.event("half_time")
                self._kickoff("A" if self.seed % 2 == 0 else "B")
            else:
                self.done = True
                self.event("full_time", score=dict(self.score))
            return
        if self.state == "dead":
            if self.k >= self.ready_k:
                if self.try_pts is None and self.try_opts is not None and self.k - self.dead_k > int(10.0 / DT):
                    self._choose_try(1)
                    return
                if self.try_opts:
                    return
                self.state = "ready"
                self.ready_k0 = self.k
            return
        if self.state == "ready":
            if (self.k - self.ready_k0) * DT >= PLAY_CLOCK_S:
                self._foul(self.offense, "delay_of_game", None)
            return
        p = self.play
        if self.ball_state == "held":
            h = self.holder
            x_t = float(to_team(self.offense, self.xy[h])[0])
            team_h = h[0]
            if team_h == self.offense and x_t > HALF_L:
                return self._td(team_h)
            if team_h != self.offense and -x_t > HALF_L:
                return self._td(team_h)
            if abs(self.xy[h][1]) > HALF_W or abs(self.xy[h][0]) > HALF_L + 3.0:
                return self._dead(h, "out_of_bounds")
            if self.fallen[h] is not None:
                return self._dead(h, "down")
            if (self.k - p["k0"]) * DT >= PLAY_MAX_S:       # the referee's termination bound of a play
                return self._dead(h, "play_time")
            tack = [o for o in self.touch[h] if self.cmd[o].get("type") == "tackle" and self.fallen[o] is None]
            if tack and self.rng.random() < self.p_tackle * DT * 3:
                self.fallen[h] = self.k
                self.stats[OTHER[team_h]]["tackles"] += 1
                if h == p["qb"] and not p["handed"] and not p["passed"] and team_h == self.offense:
                    self.stats[OTHER[team_h]]["sacks"] += 1
                self.event("tackle", runner=h, by=tack, how="down")
                return self._dead(h, "down")
            hh = self.hist[h]
            if self.touch[h] and len(hh) >= 50:
                sgn = 1.0 if team_h == self.offense else -1.0
                if sgn * (hh[-1][0] - hh[-50][0]) < 0.15:
                    self.p_contact = getattr(self, "p_contact", {})
                    c0 = self.p_contact.get(h, self.k)
                    self.p_contact[h] = c0
                    if (self.k - c0) * DT >= 1.0:
                        self.stats[OTHER[team_h]]["tackles"] += 1
                        self.event("tackle", runner=h, by=sorted(self.touch[h]), how="forward_progress")
                        return self._dead(h, "forward_progress")
                    return
            getattr(self, "p_contact", {}).pop(h, None)
            return
        if self.ball_state == "air":
            a = self.air
            f = (self.k - a["k0"]) / max(1, a["land_k"] - a["k0"])
            self.ball = np.array([*(a["p0"] + f * (a["aim"] - a["p0"])), 1.0])
            if self.k < a["land_k"]:
                return
            best, bd = None, 0.45
            for r in self.names:
                if self.fallen[r] is not None or r == a["thrower"]:
                    continue
                cr = self.xy[r] + 0.36 * np.array([math.cos(self.yaw[r]), math.sin(self.yaw[r])])
                d = float(np.hypot(*(cr - a["aim"])))
                if d < bd:
                    best, bd = r, d
            if best is None:
                self.event("incomplete", team=a["thrower"][0])
                return self._dead_los()
            self.holder = best
            self.ball_state = "held"
            if best[0] == self.offense:
                self.stats[self.offense]["comp"] += 1
                self.event("catch", robot=best)
            else:
                self.stats[best[0]]["ints"] += 1
                self.play["turnover"] = True
                self.event("interception", robot=best)

    def _td(self, team):
        self.score[team] += 6
        self.stats[team]["tds"] += 1
        self.event("touchdown", team=team)
        if self.try_pts is not None:
            self.score[team] -= 4                       # a try: 2 points (6 - 4)
            return self._after_score(team)
        self.offense = team
        self.try_opts = [1, 2]
        self.los = HALF_L - TRY2
        self._dead_spot(self.los, 0.0)
        self.state = "dead"

    def _dead_los(self):
        if self.try_pts is not None:
            return self._after_score(self.offense)
        return self._next_down(self.los)

    def _dead(self, h, why):
        x_t = float(to_team(self.offense, self.xy[h])[0])
        self.event("dead", why=why, runner=h, x=round(x_t, 2), team=h[0])
        if h[0] != self.offense:                        # an interception return: their series there
            if self.try_pts is not None:
                return self._after_score(self.offense)
            return self._new_series_at(h[0], -x_t)
        self.stats[self.offense]["yards"] += x_t - self.los
        if self.try_pts is not None:
            return self._after_score(self.offense)
        if x_t < -HALF_L:
            self.score[OTHER[self.offense]] += 2
            self.event("safety", team=OTHER[self.offense])
            return self._kickoff(OTHER[self.offense])
        return self._next_down(x_t, float(to_team(self.offense, self.xy[h])[1]))

    def _new_series_at(self, team, x_t):
        self._series(team, float(np.clip(x_t, -HALF_L + 1.0, HALF_L - 1.0)))

    def _next_down(self, x_t, y_t=0.0):
        if x_t >= self.to_gain:
            self.stats[self.offense]["firsts"] += 1
            self.event("first_down", team=self.offense, x=round(x_t, 2))
            self.los, self.down = x_t, 1
            self.to_gain = min(x_t + TO_GAIN, HALF_L)
            return self._dead_spot(x_t, y_t)
        if self.down >= 4:
            self.event("turnover_on_downs", team=self.offense)
            return self._new_series_at(OTHER[self.offense], -x_t)
        self.los, self.down = x_t, self.down + 1
        self._dead_spot(x_t, y_t)

    def run(self, max_steps=None):
        while not self.done and (max_steps is None or self.k < max_steps):
            self.step()
        return self
