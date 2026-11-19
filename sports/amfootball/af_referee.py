"""The referee of tackle American football (the NFL rules mapped onto the Booster T1; deviations AF-D* in sport.toml):
a mixin of af_world.World. Every decision is a deterministic function of the simulator state and the logged acts.

  downs        4 downs to gain 10 yd (TO_GAIN) from the scrimmage line; the line to gain is the goal line when nearer
  kicks        declared, executed by the referee (AF-D3): kickoffs (each half's start, after a touchdown with its try,
               after a field goal; the receiving team's series at its own 25), a punt (`kick: punt`, any down: the
               other team's series 40 yd downfield, never inside its own 20), a field goal (`kick: field_goal`, only
               from the opponent's 25 or nearer: 3 points, good), the try's kick (`try: 1`: 1 point, good); after
               every kick both teams are placed in the standard formation
  dead ball    AF-D4: the runner down (a geom other than its feet and hands on the ground, contacted or not), forward
               progress stopped (the runner in contact with an opponent and less than PROGRESS_M of forward progress
               over the last PROGRESS_S: dead at its most forward point), out of bounds (a foot on or over a line), a
               forward pass on the ground (incomplete), a touchdown, a recovery by a downed robot; the dead ball
               rolls on FC.DEAD_ROLL_S out of play (robots pass through it), then it is spotted: where it died between
               the hash marks, on the nearer hash mark outside them, an incomplete pass back at the previous spot
  fumbles      AF-D7 live: a ball that slips out (the grip, af_world) or a backward pass on the ground is loose: an
               upright robot's closed arm takes it (the catch rule: pickup, may advance), a downed robot touching it
               recovers it there (cover: dead), out of bounds the team last in possession keeps it (never ahead of the
               fumble), loose LOOSE_MAX_S: dead, the last team in possession, never ahead of the fumble
  scoring      touchdown 6; the try: 1 (kick, executed) or 2 (one down from the 2); field goal 3; safety 2
  fouls        AF-D5, only measurable ones: pre-snap (false start, encroachment, offside, illegal formation, delay of
               game) dead, 5 yd; illegal forward pass dead, 5 yd + loss of down; pass interference (from the
               release of a forward pass until a robot touches the ball: the pass's target and an opponent, by the
               robot that initiated the contact while not playing the ball; the defence's only on a pass not
               completed) is flagged, the play goes on and the offended team gets the better of the play's result and
               the penalty; dead-ball contact (late hit) 15 yd from the next spot. Robots run no injury risk: no
               safety fouls (head contact, roughing the passer, unnecessary roughness; amfootball-2)
  piles        AF-D8: UNPILE_S after the ball is dead, robots still down and touching another robot are lifted by the
               referee and placed upright UNPILE_GAP apart (no injury); a robot down INJURED_S is taken to its team
               area for a down (as flagfootball)
  down at the  AF-D17 (amfootball-4): a robot down (or getting up) at the snap is never offside, encroaching or a false
  snap         start by its position; one down in the neutral zone or beyond its side of it is taken to its team area
               for the down the snap starts (a robot lying beyond the line gains nothing)
  clock        two halves of HALF_S (AF-D6), as flagfootball (stops from a score to the snap; in each half's last 2 min
               also after an incomplete pass, out of bounds, a first down, a change of possession, a penalty)
  overtime     one series each from the opponent's 25, then at most OT_TRY_ROUNDS rounds of 2-point tries, then a coin
               toss from the seed (AF-D9)
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

import afconst as FC
import af_world as W

CONTROL_DT = FC.CONTROL_DT
YD = FC.YD
HALF_L, HALF_W, END_X = FC.HALF_L, FC.HALF_W, FC.END_X
SPOT_S = 5.0                          # the officials spot the ball: ready for play SPOT_S after the ball is dead,
READY_LONG_S = 15.0                   # READY_LONG_S after a kick, a change of possession, a score, a period's start
LAST_MIN_S = 120.0
DOWNS = 4
DELAYS_PER_DOWN = 3                   # the third delay of game in one down also costs the down (flagfootball FF-D11)
UNFAIR_FOULS = 3                      # the third defensive foul of one try (or of one down at the goal) awards it
TRY_CHOICE_S = 10.0                   # the try's choice within this of the touchdown, else the kick (1 point)
OT_TRY_ROUNDS = 3
INJURED_S = 20.0
INJURED_MAX_S = 30.0
LINE_MARGIN = 0.20                    # at the snap a trunk centre at least this behind (offence) / beyond (defence) the
                                      # line, less the neutral zone's half (the ball's length: NEUTRAL)
SNAP_R = 0.6                          # the snapper: an offensive robot's trunk within this of the ball spot
SNAP_TO_M = 2.0                       # the snap's receiver: behind the line, within this of the ball spot
ENCROACH_NS = 10.0                    # contact impulse between opponents in the 0.5 s window before the snap, by a robot in
                                      # the neutral zone or beyond: encroachment (L3 v L3: lining-up bumps p50 7 N s)
SET_WIN_S = 0.24                      # false start: the trunk's mean speed over this (the gait's sway averages out:
                                      # standing robots' instantaneous trunk speed p99 0.29 m/s, max 0.33)
LATE_WIN_S = 3.0                      # late hits: a new contact from LATE_S to LATE_WIN_S after the ball is dead (later, the
                                      # teams line up: contact then is encroachment's business at the ready)
LATE_V = 0.5                          # m/s: ... by a robot closing on the other at least this fast
UNPILE_NEAR_M = 1.0                   # ... and robots down within this of an opponent (their get-up next to it would be
                                      # contact before the snap)
PLAY_MAX_S = 45.0                     # a play still running after this is dead (the runner's spot; termination bound)
TIE_V = 0.05                          # m/s: who moved into whom (as flagfootball FF-D8): a smaller difference is nobody
SPOT_MAX = HALF_L - 1 * YD            # a penalty never puts the ball nearer than the 1
FOULS = {                             # why: (yards, automatic first down against the defence)
    "false_start": (FC.PEN5, False), "encroachment": (FC.PEN5, False), "offside": (FC.PEN5, False),
    "illegal_formation": (FC.PEN5, False), "delay_of_game": (FC.PEN5, False), "illegal_forward_pass": (FC.PEN5, False),
    "pass_interference": (FC.PEN10, True), "late_hit": (FC.PEN15, True),
}


def hash_y(y):
    """the lateral spot of a ball dead at y (world): where it died between the hash marks, else the nearer one"""
    return float(min(FC.HASH_Y, max(-FC.HASH_Y, float(y))))


def _n(s):
    return int(round(s / CONTROL_DT))


class Referee:
    # ------------------------------------------------------------------ state
    def _rules_reset(self):
        self.contact = {}                     # (a, b) opponents -> deque of per-step impulses (CONTACT_WINDOW_S)
        self.spot_y = 0.0                     # the ball's lateral spot (world y, between the hash marks)
        self.roll_k = None                    # the dead ball rolls (out of play) until this control step
        self._roll_next = False               # the next dead ball comes out of a play (it rolls on)
        self.flags = []
        self.progress = None
        self.setv = {r: deque(maxlen=_n(FC.SET_S)) for r in W.ROBOTS}
        self.encroach = deque(maxlen=_n(FC.SET_S))           # (k, robot): pre-snap contact from the neutral zone
        self.dead_k = 0
        self.unpiled = True
        self.late_seen = set()
        self.late_pre = set()                 # opponent pairs in contact at the dead moment or within LATE_S after it
        self.late_new = {}                    # pair -> the new contact after LATE_S: dict(k0, who)
        self.last_play = None
        self.try_team = None                  # the team that scored the touchdown whose try is pending / in play
        self.try_pts = None                   # 2 while the 2-point try is in play
        self.try_dfouls = 0
        self.try_award = False
        self.td_award = None
        self.goal_dfouls = 0
        self.td_k = 0
        self.ot = None
        self.to_gain = 0.0
        self.delays = 0
        self.down = 1
        self.refusing = {t: 0 for t in W.TEAMS}  # AF-D16: delays of game in a row without a snap, per team

    # ------------------------------------------------------------------ series, formation, kicks
    def _new_series(self, team, los_t):
        if team != getattr(self, "offense", team):            # the false-start history is in the offence's frame
            for q in self.setv.values():
                q.clear()
        self.offense = team
        self.los = float(min(los_t, SPOT_MAX))
        self.down = 1
        self.to_gain = min(HALF_L, self.los + FC.TO_GAIN)
        self.delays = 0
        self.goal_dfouls = 0

    def los_world(self):
        return float(W.from_team(self.offense, (self.los, 0.0))[0])

    def spot_world(self):
        """the ball's spot (world x, y): the scrimmage line, the lateral spot"""
        return self.los_world(), float(self.spot_y)

    def formation_spots(self, team, offence):
        """The standard formation (team frame, relative to the scrimmage line at x = 0): (dx, y, yaw) per robot number.
        Offence: the centre (1) at the ball, the quarterback (2) behind it, the line beside the centre, the back
        behind the quarterback, the receiver wide on the line; defence: the line, the linebackers, the backs."""
        n = FC.TEAM_SIZE
        if offence:
            spots = [(-0.45, 0.0), (-1.6, 0.0)]
            line = [0.7, -0.7, 1.4, -1.4, 2.1, -2.1, 2.8, -2.8]
            for i in range(max(0, FC.LINE_MIN - 1)):
                spots.append((-0.45, line[i]))
            extra = [(-2.6, 0.0), (-0.6, 5.2), (-0.6, -5.2), (-1.7, 3.5), (-1.7, -3.5), (-2.6, 1.5)]
            spots += extra[:max(0, n - len(spots))]
            yaw = 0.0
        else:
            spots = [(0.6, 0.35), (0.6, -1.05), (0.6, 1.75), (2.6, 0.0), (2.6, 2.6), (2.6, -2.6), (3.8, 5.2),
                     (3.8, -5.2), (5.5, 0.0), (0.6, 3.1), (0.6, -2.45)]
            yaw = math.pi
        return [(dx, y, yaw) for dx, y in spots[:n]]

    def formation(self):
        """Both teams placed in the standard formation at the scrimmage line (after every kick, at each period's and
        each overtime series' start, before a 2-point try)."""
        off = self.offense
        y0 = float(W.to_team(off, (0.0, self.spot_y))[1])          # the ball's lateral spot in the offence's frame
        self._roll_next = False                                     # a placement: the ball is spotted at once
        for t in W.TEAMS:
            o = t == off
            spots = self.formation_spots(t, o)
            for (dx, y, yaw), r in zip(spots, W.TEAM_ROBOTS[t]):
                if self.injured[r]:                                 # in its team area until the next snap
                    continue
                x_off = self.los + dx                               # the offence's frame
                x_off = float(np.clip(x_off, -END_X + 0.5, END_X - 0.5))
                xw, yw = W.from_team(off, (x_off, y + y0))
                self.place(r, float(xw), float(yw), W.yaw_to_team(off, 0.0 if o else math.pi))
        self.progress = None

    def _kickoff(self, receiving):
        self._new_series(receiving, FC.KICKOFF_START)
        self.spot_y = 0.0
        self.formation()
        self.event("kickoff", team=W.OTHER[receiving], receiving=receiving)
        self._enter_dead("kickoff", spot_s=READY_LONG_S)

    def declare_kick(self, team, kind):
        """A declared punt or field goal (AF-D3): from the offence, the ball dead or ready, outside a try."""
        ok = (self.state == "ready" and team == self.offense and self.try_team is None and
              self.try_pts is None and not self.done and not self.stopped and not self._period_over() and
              not self.try_award and not self.td_award)
        if ok and kind == "punt":
            ok = self.period in (1, 2)
        elif ok and kind == "field_goal":
            ok = self.los >= FC.FG_RANGE - 1e-6
        elif ok:
            ok = False
        if not ok:
            self.event("kick_refused", team=team, kind=kind)
            return False
        if self.period in (1, 2):                         # the kick's game time, running clock or not
            self.clock_s += FC.KICK_CLOCK_S
        off = self.offense
        self.team_stats[off]["plays"] += 1
        if kind == "punt":
            to = max(FC.PUNT_MIN, -(self.los + FC.PUNT_NET))
            self.team_stats[off]["punts"] += 1
            self.event("punt", team=off, from_x=round(self.los, 2), to_x=round(-to, 2))
            self._last_min_stop()
            if self.ot is not None:
                return self._ot_series_over()
            self._new_series(W.OTHER[off], to)
            self.spot_y = 0.0
            self.formation()
            self._enter_dead("punt", spot_s=READY_LONG_S)
            return True
        self.score[off] += 3
        self.team_stats[off]["field_goals"] += 1
        self.scoring.append(dict(k=self.k, team=off, kind="field_goal", period=self.period))
        self.event("field_goal", team=off, good=True, los=round(self.los, 2), score=dict(self.score))
        self.clock_running = False
        if self.ot is not None:
            return self._ot_series_over()
        self._kickoff(W.OTHER[off])
        self._stop("score", team=off)
        return True

    def choose_try(self, team, pts):
        """After a touchdown: 1 = the kick (executed: 1 point), 2 = one down from the 2."""
        if self.try_team != team or self.try_pts is not None or self.state not in ("dead", "ready") or \
                self.ot is not None and self.period == "ot_try":
            return
        if pts == 1:
            self.event("try_choice", team=team, points=1)
            self.event("try_kick", team=team, good=True)
            return self._try_over(1, "kick")
        self.event("try_choice", team=team, points=2)
        self.try_pts = 2
        self._new_series(team, HALF_L - FC.TRY2)
        self.to_gain = HALF_L
        self.try_dfouls = 0
        self.spot_y = 0.0
        self.formation()
        self._enter_dead("try", spot_s=SPOT_S)

    # ------------------------------------------------------------------ dead ball
    def _enter_dead(self, why, spot_s=SPOT_S):
        roll = self._roll_next
        self._roll_next = False
        self.state = "dead"
        self.ball_state = "dead"
        self.air = None
        self.play = None
        self.flags = []
        self.progress = None
        if roll:                                          # out of a play: the ball rolls on out of play, then spotted
            self.roll_ball(*self.spot_world(), until_k=self.k + _n(FC.DEAD_ROLL_S))
        else:                                             # a placement (kicks, periods, tries, pre-snap fouls): at once
            self.spot_ball(*self.spot_world())
        self.ready_k = self.k + _n(spot_s)
        self.dead_why = why
        self.dead_k = self.k
        self.unpiled = False
        self.late_seen = set()
        self.late_pre = {key for key, v in self.contacts.opp_imp.items() if v > 0.0}
        self.late_new = {}
        for r in W.ROBOTS:
            if r not in self.joint and self.prog[r]["type"] in ("throw", "tackle"):
                self.prog[r] = dict(type="stand")

    def _dead_step(self):
        if self.roll_k is not None and self.k >= self.roll_k:
            self.spot_ball(*self.ball_spot)               # the officials spot the dead ball
        if self.try_award:
            self.try_award = False
            return self._try_over(self.try_pts or 2, "awarded")
        if self.td_award:
            team, self.td_award = self.td_award, None
            return self._touchdown(team, None)
        self._late_hits()
        if not self.unpiled and (self.k - self.dead_k) * CONTROL_DT >= FC.UNPILE_S - 1e-9:
            self.unpiled = True
            self._unpile()
        if self.try_team is not None and self.try_pts is None:
            if (self.k - self.td_k) * CONTROL_DT >= TRY_CHOICE_S - 1e-9:
                self.choose_try(self.try_team, 1)
            return
        if self.k >= self.ready_k:
            if self._period_over():
                return self._period_end()
            self.state = "ready"
            self.ready_k0 = self.k
            self.encroach.clear()
            if self.period in (1, 2) and not self.clock_running and self._clock_restarts():
                self.clock_running = True
            self.event("ready", team=self.offense, down=self.down, los=round(self.los, 2),
                       to_gain=round(self.to_gain, 2), try_pts=self.try_pts)

    def _track_set(self):
        """the offence's trunk positions (its frame) over the last SET_S, for the false-start rule"""
        d, off = self.d, self.offense
        for r in W.TEAM_ROBOTS[off]:
            p = W.to_team(off, self.rob[r].xy(d))
            self.setv[r].append((float(p[0]), float(p[1])))

    def _ready_step(self):
        off = self.offense
        if self.try_team is not None and self.try_pts is None:
            return
        for key in sorted(self.contact):                     # encroachment: contact across the line before the snap,
            if self.contacts.opp_imp.get(key, 0.0) > 0.0 and sum(self.contact[key]) >= ENCROACH_NS:   # judged at the
                if self.fallen[key[0]] is not None or self.fallen[key[1]] is not None:              # snap (_do_snap)
                    continue                                  # a robot down or getting up next to an opponent
                who = self._mover(*key)
                if who is not None and self._in_neutral_zone(who):   # by a robot in the neutral zone or beyond
                    self.encroach.append((self.k, who))
        if (self.k - self.ready_k0) * CONTROL_DT >= FC.PLAY_CLOCK_S:
            return self._foul_dead(off, "delay_of_game", None)

    def _in_neutral_zone(self, r):
        """robot r's trunk centre in the neutral zone or beyond its side of it (the snap's offside limit)"""
        lim = FC.NEUTRAL / 2 + LINE_MARGIN - 0.12
        x = self._tx(r)
        return x > self.los - lim if r[0] == self.offense else x < self.los + lim

    # ------------------------------------------------------------------ the snap
    def _snap(self, name, k):
        if self.state != "ready" or name[0] != self.offense or self.injured[name] or \
                (self.try_team is not None and self.try_pts is None):
            return
        to = self._mate(name, k)
        if to is None or self.injured[to] or self.fallen[to] is not None or self.fallen[name] is not None:
            return
        spot = W.to_team(self.offense, self.ball_spot)
        me = W.to_team(self.offense, self.rob[name].xy(self.d))
        rx = W.to_team(self.offense, self.rob[to].xy(self.d))
        if np.hypot(*(me - spot)) > SNAP_R or rx[0] >= self.los or np.hypot(*(rx - spot)) > SNAP_TO_M:
            self.event("snap_refused", team=self.offense, robot=name)
            return
        self._do_snap(name, to)

    def _do_snap(self, snapper, qb):
        off, dfn = self.offense, W.OTHER[self.offense]
        lim = FC.NEUTRAL / 2 + LINE_MARGIN - 0.12             # the trunk's front is ~0.12 m ahead of its centre
        down = [r for r in W.ROBOTS if r not in self.absent and not self.injured[r] and self.fallen[r] is not None
                and self._in_neutral_zone(r)]                # AF-D17: a robot down (or getting up) at the snap is never
        on = [r for r in W.TEAM_ROBOTS[off] if not self.injured[r] and r not in down]   # offside: one in the neutral
        for r in on:                                          # zone or beyond sits the down out (below)
            if self._tx(r) > self.los - lim:
                return self._foul_dead(off, "encroachment" if r != snapper else "false_start", r) \
                    if self._tx(r) > self.los + 0.05 else self._foul_dead(off, "offside", r)
        for r in W.TEAM_ROBOTS[dfn]:
            if not self.injured[r] and r not in down and self._tx(r) < self.los + lim:
                return self._foul_dead(dfn, "offside", r)
        late = [who for k, who in self.encroach if self.k - k <= _n(FC.SET_S)]
        if late:                                              # contact in the last SET_S before the snap: the lines
            who = late[0]                                     # were not separate when the ball was snapped
            return self._foul_dead(who[0], "encroachment" if who[0] != off else "false_start", who)
        movers, back = [], []
        m = _n(SET_WIN_S)
        for r in on:
            hist = list(self.setv[r])
            moved, fwd = False, False
            for i in range(m, len(hist)):
                dx, dy = hist[i][0] - hist[i - m][0], hist[i][1] - hist[i - m][1]
                if math.hypot(dx, dy) > FC.SET_V * SET_WIN_S:
                    moved = True
                if dx > 0.02:
                    fwd = fwd or math.hypot(dx, dy) > FC.SET_V * SET_WIN_S
            if moved:
                movers.append(r)
                if not fwd:
                    back.append(r)
        if movers:                                         # one robot in motion sideways or backwards is allowed
            bad = [r for r in movers if r not in back[:1]]
            if bad:
                return self._foul_dead(off, "false_start", bad[0])
        n_line = sum(1 for r in on if self.los - lim - FC.LINE_DEPTH <= self._tx(r) <= self.los)
        if n_line < min(FC.LINE_MIN, len(on)):
            return self._foul_dead(off, "illegal_formation", None)
        for r in down:                                     # AF-D17: taken to its team area for this down (it gains
            self._take_off(r, why="down_beyond_line")      # nothing by lying beyond the line)
        self.state = "play"
        self.refusing[off] = 0                             # AF-D16: a snap ends the refusal count
        self.play = dict(k0=self.k, qb=qb, snapper=snapper, handed=False, passed=False, forward=False, turnover=False,
                         carried_beyond=False, passer=None, release_k=None, target=None, poss_x=None, poss_ez=False,
                         changed=False, change_k=None, flagged=set())
        self.flags = []
        self._hold(qb, "right")
        self.ball_state = "held"
        self.clock_running = self.period in (1, 2) or self.clock_running
        self.team_stats[off]["plays"] += 1
        for r in W.ROBOTS:                                   # an injured robot sits out the down it was taken off in
            inj = self.injured[r]
            if inj is not None and inj.get("served"):
                self.injured[r] = None
                self.event("back_on", robot=r)
            elif inj is not None:
                inj["served"] = True
        self.event("snap", team=off, robot=snapper, to=qb, down=self.down, los=round(self.los, 2),
                   to_gain=round(self.to_gain, 2), try_pts=self.try_pts)

    # ------------------------------------------------------------------ the step
    def _referee(self, pairs=None):
        d = self.d
        self._windows()
        for r in W.ROBOTS:
            if r in self.absent:
                continue
            self.stats[r]["run_m"] += float(np.hypot(*(self.rob[r].xy(d) - self._prev_xy[r])))
            self._prev_xy[r] = self.rob[r].xy(d)
            self._fall_step(r)
        if self.state in ("dead", "ready"):
            self._track_set()
        if self.state == "dead":
            return self._dead_step()
        if self.state == "ready":
            return self._ready_step()
        if self.state != "play":
            return
        self._live_fouls()
        if self.state != "play":
            return
        if (self.k - self.play["k0"]) * CONTROL_DT >= PLAY_MAX_S - 1e-9:     # the termination bound of a play
            self.event("play_time")
            if self.ball_state == "held":
                h = self.holder
                return self._end(self._spot_result(h, float(W.to_team(h[0], self.ball_pos()[:2])[0]), "play_time"))
            if self.ball_state == "air" and self.air.get("forward"):
                return self._end(dict(why="incomplete", team=self.offense, x=self.los, incomplete=True))
            a = self.air or {}
            t = a.get("team", self.offense)
            x0 = a.get("x_team", a.get("x0_team"))          # the fumble's or the backward pass's spot
            x = float(W.to_team(t, self.ball_pos()[:2])[0])
            x = min(x, x0) if x0 is not None else x
            if x <= -HALF_L:
                return self._end(self._own_end_zone(t, "play_time"))
            return self._end(dict(why="play_time", team=t, x=x))
        if self.ball_state == "held":
            return self._carrier_step()
        if self.ball_state == "loose":
            return self._loose_step()
        if self.ball_state == "air":
            return self._air_step()

    def _windows(self):
        c = self.contacts
        n = _n(FC.CONTACT_WINDOW_S)
        for key in set(self.contact) | set(c.opp_imp):
            self.contact.setdefault(key, deque(maxlen=n)).append(c.opp_imp.get(key, 0.0))

    def _win(self, dq, since_k):
        """the window's impulse from control step since_k on"""
        if dq is None:
            return 0.0
        m = min(len(dq), max(0, self.k - since_k))
        return float(sum(list(dq)[len(dq) - m:])) if m else 0.0

    def _mover(self, a, b, vmin=0.0):
        """the robot that moved into the other (flagfootball FF-D8), None on a tie (or when it closed on the other
        slower than vmin)"""
        d = self.d
        pa, pb = self.rob[a].xy(d), self.rob[b].xy(d)
        u = (pb - pa) / max(1e-6, float(np.hypot(*(pb - pa))))
        va, vb = float(self.rob[a].vel(d) @ u), float(-(self.rob[b].vel(d) @ u))
        if abs(va - vb) < TIE_V or max(va, vb) < vmin:
            return None
        return a if va > vb else b

    def _carrier_step(self):
        p, h, c = self.play, self.holder, self.contacts
        t = h[0]
        x = float(W.to_team(t, self.ball_pos()[:2])[0])
        inb = self._in_bounds_runner(h)
        if inb and x > HALF_L:
            return self._end(dict(why="touchdown", team=t, score="td", runner=h))
        if self.fallen[h] is not None or h in c.ground_bad:
            self._tackle_event(h, "down", x)
            return self._end(self._spot_result(h, x, "down"))
        if not inb:
            self._last_min_stop()
            return self._end(self._spot_result(h, x, "out_of_bounds"))
        pr = self.progress
        if c.touch.get(h):
            if pr is None or pr["runner"] != h:
                pr = self.progress = dict(runner=h, k0=self.k, last=self.k, xs=deque(maxlen=_n(FC.PROGRESS_S) + 1),
                                          best=x, by=set())
            pr["last"] = self.k
            pr["by"] |= set(c.touch[h])
        if pr is not None and pr["runner"] == h:
            if (self.k - pr["last"]) * CONTROL_DT > FC.CONTACT_GAP_S + 1e-9:
                self.progress = None
            else:
                pr["xs"].append(x)
                pr["best"] = max(pr["best"], x)
                if c.touch.get(h) and (self.k - pr["k0"]) * CONTROL_DT >= FC.PROGRESS_S - 1e-9 and \
                        len(pr["xs"]) == pr["xs"].maxlen and max(pr["xs"]) - pr["xs"][0] < FC.PROGRESS_M:
                    self._tackle_event(h, "forward_progress", pr["best"])
                    return self._end(self._spot_result(h, pr["best"], "forward_progress"))
        if not p["turnover"] and t == self.offense and x > self.los:
            p["carried_beyond"] = True
        if x > -HALF_L:
            p["poss_ez"] = False                              # the carrier left its own end zone

    def _tackle_event(self, h, how, x):
        pr = self.progress if self.progress and self.progress["runner"] == h else None
        by = sorted((pr or {}).get("by") or self.contacts.touch.get(h) or ())
        for o in by:
            self.stats[o]["tackles"] += 1
        self.event("tackle", runner=h, by=by, how=how, x=round(x, 2), team=h[0])

    def _own_end_zone(self, t, why, runner=None):
        """The ball dead in team t's own end zone in t's possession: a touchback when the opponent put it there (t
        gained it in its end zone this play and never left it), else a safety."""
        p = self.play or {}
        if t != self.offense and p.get("poss_ez"):
            return dict(why=why, team=t, x=FC.TOUCHBACK, touchback=True, runner=runner)
        return dict(why=why, team=t, score="safety", runner=runner)

    def _spot_result(self, h, x, why):
        """The play over with runner h (its team's frame x): the next spot, a safety or a touchback."""
        t = h[0]
        if x <= -HALF_L:
            return self._own_end_zone(t, why, h)
        return dict(why=why, team=t, x=float(min(x, HALF_L - 0.05)), runner=h)

    def _air_step(self):
        a = self.air
        catcher = None if a.get("grounded") else self._catch(a)
        if catcher is not None:
            return self._caught(catcher)
        if self.contacts.ball_floor or (self.k - a["k0"]) * CONTROL_DT > W.AIR_MAX_S:
            if a["forward"]:
                self.event("incomplete", thrower=a["thrower"], forward=True)
                self._last_min_stop()
                return self._end(dict(why="incomplete", team=self.offense, x=self.los, incomplete=True))
            return self._make_loose(a["thrower"], a["team"], a["x0_team"], why="backward_pass")

    def _make_loose(self, name, team, x_team, why="fumble"):
        self.air = dict(k0=self.k, thrower=name, team=team, x_team=float(x_team), fumble=True, forward=False,
                        x0=self._bx(), excl=False)
        self.ball_state = "loose"
        self._set_ball_affinity()
        if why != "fumble":
            self.event("loose", why=why, robot=name, team=team)

    def _loose_step(self):
        a, c = self.air, self.contacts
        bp = self.ball_pos()
        t = a["team"]
        xt = float(W.to_team(t, bp[:2])[0])
        if abs(bp[1]) >= HALF_W or abs(bp[0]) >= END_X:
            self.event("dead", why="fumble_out_of_bounds", x=round(xt, 2), team=t)
            if xt >= END_X - 1e-6 or (xt > HALF_L and abs(bp[1]) >= HALF_W):
                return self._end(dict(why="fumble_out_of_bounds", team=W.OTHER[t], x=FC.TOUCHBACK, touchback=True))
            if xt <= -HALF_L:
                return self._end(self._own_end_zone(t, "fumble_out_of_bounds"))
            return self._end(dict(why="fumble_out_of_bounds", team=t, x=min(xt, a["x_team"])))
        el = (self.k - a["k0"]) * CONTROL_DT
        for r in sorted(c.ball_touch):
            if r in self.absent or self.injured[r] or (r == a["thrower"] and el < FC.FUMBLER_EXCLUDE_S):
                continue
            if (self.fallen[r] is not None or r in c.ground_bad) and r in c.ball_cover:
                return self._recover_cover(r)
        catcher = self._catch(a)
        if catcher is not None:
            return self._caught(catcher)
        if el >= FC.LOOSE_MAX_S - 1e-9:
            x = min(xt, a["x_team"])
            self.event("dead", why="loose_timeout", x=round(x, 2), team=t)
            if x <= -HALF_L:
                return self._end(self._own_end_zone(t, "loose_timeout"))
            return self._end(dict(why="loose_timeout", team=t, x=x))

    def _recover_cover(self, r):
        a = self.air
        t = r[0]
        x = float(W.to_team(t, self.ball_pos()[:2])[0])
        self.stats[r]["recoveries"] += 1
        if t != a["team"]:
            self.team_stats[a["team"]]["turnovers"] += 1
        self.event("recovery", robot=r, team=t, how="cover", x=round(x, 2))
        if self.play is not None and t != a["team"]:
            self._possession(t, x)
        if x > HALF_L:
            return self._end(dict(why="fumble_cover", team=t, score="td", runner=r))
        if x <= -HALF_L:
            return self._end(self._own_end_zone(t, "fumble_cover", r))
        return self._end(dict(why="fumble_cover", team=t, x=x, runner=r))

    def _after_catch(self, r, a):
        """af_world._caught's referee part: a pass caught (or intercepted) or a loose ball picked up."""
        t = r[0]
        x = float(W.to_team(t, self.ball_pos()[:2])[0])
        prev = a["team"]
        if a.get("fumble"):
            self.stats[r]["recoveries"] += 1
            self.event("recovery", robot=r, team=t, how="pickup", x=round(x, 2))
        if t != prev:
            if not a.get("fumble"):
                self.stats[r]["interceptions"] += 1
                self.event("interception", robot=r, thrower=a["thrower"])
            self.team_stats[prev]["turnovers"] += 1
        else:
            if not a.get("fumble"):
                if a["forward"]:
                    if self.play is not None:
                        self.play["completed"] = True
                    self.stats[r]["completions"] += 1
                    self.stats[a["thrower"]]["completions"] += 1
                    self.team_stats[t]["completions"] += 1
                self.event("catch", robot=r, thrower=a["thrower"], forward=a["forward"])
        if t != prev:
            self._possession(t, x)
        if x > HALF_L and self._in_bounds_runner(r):
            return self._end(dict(why="touchdown", team=t, score="td", runner=r))

    def _illegal_pass(self, name):
        """an illegal forward pass (beyond the line, a second one, after a change of possession or a run beyond the
        line): the ball dead at once; flagged with the play's other flags (5 yd and the loss of the down)"""
        p = self.play
        t = name[0]
        if p.get("changed"):
            self.team_stats[t]["penalties"] += 1
            self.stats[name]["fouls"] += 1
            self.event("foul", team=t, why="illegal_forward_pass", robot=name, kind="live", down=self.down)
            x = float(W.to_team(t, self.ball_pos()[:2])[0])
            x = x - min(FC.PEN5, 0.5 * (x + HALF_L))
            if x <= -HALF_L:
                return self._end(self._own_end_zone(t, "illegal_forward_pass", name))
            return self._end(dict(why="illegal_forward_pass", team=t, x=x))
        self._flag(t, "illegal_forward_pass", name)
        return self._end(dict(why="illegal_forward_pass", team=self.offense, x=self.los, incomplete=True))

    def _possession(self, t, x):
        """team t gained the ball at x (its frame) during the play"""
        p = self.play
        if p is None:
            return
        p["turnover"] = t != self.offense
        p["changed"] = True
        p["change_k"] = self.k if p.get("change_k") is None else p["change_k"]
        p["poss_x"] = x
        p["poss_ez"] = x <= -HALF_L

    # ------------------------------------------------------------------ contact fouls
    def _flag(self, team, why, robot, other=None, x=None, k=None):
        key = (why, robot, other)
        if key in self.play["flagged"]:
            return
        self.play["flagged"].add(key)
        bp = self.ball_pos()[:2]
        f = dict(team=team, why=why, robot=robot, other=other, k=self.k if k is None else k, x=x,
                 bx={t: float(W.to_team(t, bp)[0]) for t in W.TEAMS})
        self.flags.append(f)
        self.stats[robot]["fouls"] += 1
        self.event("foul", team=team, why=why, robot=robot, kind="live", down=self.down)

    def _live_fouls(self):
        """pass interference (NFL 8-5, amfootball-2): from the release of a forward pass until a robot other than the
        passer touches the ball, contact of PI_NS or more (from the release on) between the pass's target beyond the
        scrimmage line and an opponent, by the robot that moved into the other while it was not playing the ball
        (_playing_ball). The offence's is flagged at once (the defence takes the better: a completion called back);
        the defence's is kept and flagged at the play's end only if the pass was not completed (incomplete or
        intercepted; on a completion the offence would decline it)"""
        p, c, a = self.play, self.contacts, self.air
        if self.ball_state != "air" or not a or not a.get("forward") or not p.get("target") or a.get("touched"):
            return
        if any(r != a["thrower"] for r in c.ball_touch):
            a["touched"] = True                           # the ball touched: no pass interference from now on
            return
        tg, since, P = p["target"], p["release_k"], None
        for key in sorted(self.contact):
            if tg not in key or c.opp_imp.get(key, 0.0) <= 0.0 or self._win(self.contact[key], since) < FC.PI_NS:
                continue
            o = key[0] if key[1] == tg else key[1]
            who = self._mover(tg, o)
            x = float(W.to_team(self.offense, self.rob[tg].xy(self.d))[0])
            if who is None or x <= self.los or self.fallen[who] is not None:   # a tie: nobody's; behind the line:
                continue                                  # blocking; a robot falling into another moves nobody
            if P is None:
                P = self._landing()
            if self._playing_ball(who, tg if who == o else o, P):
                continue
            if who == o:
                dpi = p.setdefault("dpi", [])
                if not any(f[2] == o for f in dpi):
                    dpi.append((o[0], "pass_interference", o, tg, x, self.k))
            else:
                self._flag(tg[0], "pass_interference", tg, o)

    def _landing(self):
        """where the pass in the air comes down to CATCH_Z (world xy; no wind, the ball's drag): its own position
        once below CATCH_Z and falling"""
        bp, bv = self.ball_pos(), self.ball_v()
        vh = float(np.hypot(bv[0], bv[1]))
        if vh < 1e-6 or (bp[2] <= FC.CATCH_Z and bv[2] < 0.0):
            return bp[:2].copy()
        rng = self._flight_range(float(np.linalg.norm(bv)), math.atan2(float(bv[2]), vh), float(bp[2])) or 0.0
        return bp[:2] + rng * bv[:2] / vh

    def _playing_ball(self, r, other, P):
        """robot r plays the ball (a pass coming down at P): it has position on the ball, no more than PI_SIDE_M
        farther from P than the other robot (side by side or ahead of it: contact from farther away goes through the
        opponent, NFL 8-5-3), and it goes for the ball: it closes on P at PI_PLAY_V or more or stands within PI_PLAY_R
        of P (in reach to catch or bat it)"""
        d = self.d
        xy = self.rob[r].xy(d)
        dist = float(np.hypot(*(P - xy)))
        if dist > float(np.hypot(*(P - self.rob[other].xy(d)))) + FC.PI_SIDE_M:
            return False
        return dist <= FC.PI_PLAY_R or float(self.rob[r].vel(d) @ ((P - xy) / max(1e-6, dist))) >= FC.PI_PLAY_V

    def _late_hits(self):
        """dead-ball fouls (amfootball-2): a late hit is a NEW contact after the whistle that knocks the opponent down:
        two opponents not in contact at the dead moment nor within LATE_S after it touch between LATE_S and LATE_WIN_S
        after it, the robot that moved into the other (on its feet, closing at LATE_V or more when the contact begins)
        the hitter, the other on its feet then; the contact's impulse over its first CONTACT_WINDOW_S reaches LATE_NS (a
        floor that ignores brushes) and the other falls within LATE_FALL_S of the contact's start. Contacts that
        continue from the play (piles, robots pressing while lining up), contacts nobody began, contact with a robot
        already down and a bump that knocks nobody down never count (calibration: afconst.py)."""
        c = self.contacts
        for key, nc in sorted(self.late_new.items()):        # a hit pending: is its victim knocked down?
            if not nc["hit"] or key in self.late_seen:
                continue
            v = nc["victim"]
            if self.fallen[v] is not None and self.fallen[v] >= nc["k0"]:
                self.late_seen.add(key)
                self._deadball_foul(nc["who"][0], "late_hit", nc["who"], v)
            elif self.k - nc["k0"] > _n(FC.LATE_FALL_S):
                nc["hit"] = False
        t = self.k - self.dead_k
        touching = sorted(key for key, v in c.opp_imp.items() if v > 0.0)
        if t <= _n(FC.LATE_S):
            self.late_pre.update(touching)
            return
        if t > _n(LATE_WIN_S):
            return
        for key in touching:
            if key in self.late_pre or key in self.late_seen:
                continue
            nc = self.late_new.get(key)
            if nc is None:
                who = self._mover(*key, vmin=LATE_V)
                other = None if who is None else (key[0] if key[1] == who else key[1])
                if who is None or self.fallen[who] is not None or self.fallen[other] is not None:
                    self.late_pre.add(key)                    # nobody's contact, a falling hitter, a robot down
                    continue
                nc = self.late_new[key] = dict(k0=self.k, who=who, victim=other, hit=False)
            if nc["hit"] or self.k - nc["k0"] >= _n(FC.CONTACT_WINDOW_S):   # the hit: its first CONTACT_WINDOW_S
                continue
            if self._win(self.contact[key], nc["k0"] - 1) >= FC.LATE_NS:     # from the contact's first step on
                nc["hit"] = True

    def _deadball_foul(self, team, why, robot, other):
        self.team_stats[team]["penalties"] += 1
        self.stats[robot]["fouls"] += 1
        enforce = self.try_team is None and self.try_pts is None and self.dead_why not in (
            "kickoff", "punt", "touchdown", "half_time", "overtime", "try", "start") and self.ot is None
        self.event("foul", team=team, why=why, robot=robot, other=other, kind="dead_ball", enforced=enforce)
        if not enforce:
            return
        y = FOULS[why][0]
        if team == self.offense:
            self.los -= min(y, 0.5 * (self.los + HALF_L))
        else:
            self.los = min(SPOT_MAX, self.los + min(y, 0.5 * (HALF_L - self.los)))
            self.down = 1
            self.to_gain = min(HALF_L, self.los + FC.TO_GAIN)
            self.team_stats[self.offense]["first_downs"] += 1
            self.event("first_down", team=self.offense, x=round(self.los, 2), by="penalty")
        self.respot_ball(*self.spot_world())
        self._last_min_stop()

    # ------------------------------------------------------------------ the play's end, the flags
    def _end(self, R):
        """The play is over with result R (dict: why, team in possession, x in its frame | score td / safety |
        touchback | incomplete); the live-ball flags are settled first."""
        p = self.play or {}
        if p.get("dpi") and not p.get("completed"):        # the defence's pass interference: on a pass not completed
            for f in p["dpi"]:
                self._flag(*f)
        if self.flags:
            R = self._settle_flags(R)
        self.spot_y = self._lateral(R)
        self._roll_next = True
        self.state = "play_over"
        self.last_play = dict(why=R.get("why"), team=R.get("team"), x=None if R.get("x") is None else round(R["x"], 2),
                              score=R.get("score"))
        if R.get("why") not in ("touchdown",) and R.get("score") != "td" and R.get("runner") and \
                R.get("why") in ("down", "forward_progress", "out_of_bounds"):
            self.event("dead", why=R["why"], runner=R["runner"], x=round(R.get("x", 0.0) or 0.0, 2), team=R["team"])
        return self._apply(R)

    def _lateral(self, R):
        """the next lateral spot (world y) after the play's result R (AF-D4): the middle after a score or a
        touchback; the previous spot after an incomplete pass, a replay or a penalty enforced from the previous spot;
        else where the ball died, between the hash marks"""
        if R.get("score") or R.get("touchback"):
            return 0.0
        if R.get("incomplete") or R.get("replay") or R.get("offsetting") or \
                (R.get("why") in ("penalty", "illegal_forward_pass") and not R.get("from_end")):
            return float(self.spot_y)
        return hash_y(self.ball_pos()[1])

    def _value(self, R):
        """The result's worth to the offence (the team that snapped): which result a team accepts."""
        off = self.offense
        if R.get("offsetting"):
            return 0.0
        if R.get("score") == "td":
            return 1000.0 if R["team"] == off else -1000.0
        if R.get("score") == "safety":
            return -500.0 if R["team"] == off else 500.0
        if self.try_pts is not None:
            return 300.0 if R.get("replay") else 0.0
        t = R["team"]
        x = float(R["x"])
        if t != off:
            return -100.0 - x
        if R.get("replay"):
            return 100.0 + x + 8.0
        fd = R.get("first_down") or x >= self.to_gain - 1e-9
        if not fd and self.down >= DOWNS:
            return -100.0 + x
        return 100.0 + x + (30.0 if fd else 0.0) - (0.0 if fd else 8.0)

    def _penalty_results(self, f, R):
        off, base = self.offense, self.los
        y, auto = FOULS[f["why"]]
        out = []
        if self.try_pts is not None:                       # a try: the penalty replays it (half the distance)
            if f["team"] != off:
                x = min(SPOT_MAX, base + min(y, 0.5 * (HALF_L - base)))
            else:
                x = max(1.0, base - min(y, 0.5 * (base + HALF_L)))
            return [dict(why="penalty", team=off, x=x, replay=True, penalty=f)]
        if f["why"] == "illegal_forward_pass":
            x = base - min(y, 0.5 * (base + HALF_L))
            return [dict(why="penalty", team=off, x=x, loss_of_down=True, penalty=f)]
        if f["team"] != off:
            if f["why"] == "pass_interference" and f.get("x") is not None:
                x = min(SPOT_MAX, max(f["x"], base + 1 * YD))
            else:
                x = min(SPOT_MAX, base + min(y, 0.5 * (HALF_L - base)))
            out.append(dict(why="penalty", team=off, x=x, first_down=auto or x >= self.to_gain, replay=not auto
                            and x < self.to_gain, penalty=f))
            if f["why"] != "pass_interference" and R.get("team") == off and R.get("x") is not None and \
                    not R.get("score") and not R.get("incomplete") and not R.get("touchback"):
                x2 = min(SPOT_MAX, R["x"] + min(y, 0.5 * (HALF_L - R["x"])))
                out.append(dict(why="penalty", team=off, x=x2, first_down=True, penalty=f, from_end=True))
        else:
            x = base - min(y, 0.5 * (base + HALF_L))
            out.append(dict(why="penalty", team=off, x=x, replay=True, penalty=f))
        return out

    def _settle_flags(self, R):
        p = self.play or {}
        ck = p.get("change_k")
        post = [f for f in self.flags if ck is not None and f["k"] >= ck]
        if post:                                           # fouls after a change of possession: enforced from the
            self.flags = [f for f in self.flags if f not in post]   # end of the play (no option), possession kept
            if self.flags:
                R = self._settle_flags(R)
            for f in post:
                self.event("foul_settled", team=f["team"], why=f["why"], robot=f["robot"], accepted=True)
                self.team_stats[f["team"]]["penalties"] += 1
                y = FOULS[f["why"]][0]
                if R.get("score") == "td" and f["team"] == R.get("team"):   # the scoring team fouled: no touchdown,
                    x0 = min(SPOT_MAX, f["bx"][f["team"]])                  # its foul enforced from where it was
                    R = dict(why="foul", team=f["team"], x=x0, runner=R.get("runner"))
                if R.get("score") or R.get("x") is None or R.get("team") not in W.TEAMS:
                    continue
                x = float(R["x"])
                x = x - min(y, 0.5 * (x + HALF_L)) if f["team"] == R["team"] else min(SPOT_MAX, x + min(y, 0.5 * (HALF_L - x)))
                R = dict(R, x=x, touchback=False)
            return R
        off = self.offense
        dfl = [f for f in self.flags if f["team"] != off]
        ofl = [f for f in self.flags if f["team"] == off]
        if dfl and ofl:
            self.event("offsetting_fouls")
            return dict(why="offsetting", team=off, x=self.los, replay=True, offsetting=True)
        cands = [R]
        for f in (dfl or ofl):
            cands += self._penalty_results(f, R)
        pick = max if dfl else min
        best = pick(cands, key=self._value)
        for f in self.flags:
            acc = best is not R and best.get("penalty") is f
            self.event("foul_settled", team=f["team"], why=f["why"], robot=f["robot"], accepted=acc)
            if acc:
                self.team_stats[f["team"]]["penalties"] += 1
        self._last_min_stop()
        return best

    def _apply(self, R):
        if R.get("score") == "td":
            return self._touchdown(R["team"], R.get("runner"))
        if R.get("score") == "safety":
            return self._safety(R["team"])
        if self.try_pts is not None:
            if R.get("replay"):
                pen = R.get("penalty")
                if pen is not None and pen["team"] != self.offense:
                    self.try_dfouls += 1
                    if self.try_dfouls >= UNFAIR_FOULS:
                        self.event("unfair_tactics", team=pen["team"], awarded=2)
                        return self._try_over(2, "awarded")
                self.los = max(1.0, min(SPOT_MAX, float(R["x"])))
                return self._enter_dead("foul")
            return self._try_over(0, R.get("why"))
        t = R["team"]
        if R.get("replay") and t == self.offense:
            self.los = float(R["x"])
            return self._enter_dead("foul")
        if (self.play or {}).get("changed") and not R.get("touchback"):
            self._last_min_stop()                          # the ball changed hands in the play: fresh downs
            return self._turnover_series(t, float(R["x"]))
        if R.get("touchback"):
            self.event("touchback", team=t)
            return self._turnover_series(t, FC.TOUCHBACK)
        if t != self.offense:
            self._last_min_stop()
            return self._turnover_series(t, float(R["x"]))
        if R.get("replay"):
            self.los = float(R["x"])
            self.to_gain = min(HALF_L, max(self.to_gain, self.los + 1e-6)) if self.to_gain > self.los else \
                min(HALF_L, self.los + FC.TO_GAIN)
            return self._enter_dead("foul")
        if R.get("loss_of_down"):
            return self._next_down(float(R["x"]), "foul")
        if R.get("first_down"):
            return self._first_down(float(R["x"]), by="penalty")
        if R.get("incomplete"):
            return self._next_down(self.los, "incomplete")
        return self._next_down(float(R["x"]), R.get("why"))

    def _first_down(self, spot, by=None):
        off = self.offense
        self.team_stats[off]["first_downs"] += 1
        self.event("first_down", team=off, x=round(spot, 2), **({"by": by} if by else {}))
        self._last_min_stop()
        self.los, self.down, self.delays = min(spot, SPOT_MAX), 1, 0
        self.to_gain = min(HALF_L, self.los + FC.TO_GAIN)
        return self._enter_dead("first_down")

    def _next_down(self, spot, why):
        off = self.offense
        self.goal_dfouls = 0
        if spot <= -HALF_L:
            return self._safety(off)
        if spot >= self.to_gain - 1e-9:
            return self._first_down(spot)
        self.down += 1
        self.los = spot
        self.delays = 0
        if self.down > DOWNS:
            self.event("turnover_on_downs", team=off)
            self.team_stats[off]["turnovers"] += 1
            self._last_min_stop()
            return self._turnover_series(W.OTHER[off], -spot)
        return self._enter_dead(why)

    def _turnover_series(self, team, los_t):
        if self.ot is not None:
            return self._ot_series_over()
        self._new_series(team, los_t)
        self._enter_dead("change_of_possession", spot_s=READY_LONG_S)

    def _touchdown(self, team, runner):
        if self.try_pts is not None:                         # a 2-point try converted (or the defence's return: 2)
            return self._try_over(2, "good", team=team)
        if self.ot is not None and team != self.offense:     # a defensive touchdown in overtime ends the series
            self.score[team] += 6
            self.scoring.append(dict(k=self.k, team=team, kind="touchdown", robot=runner, period=self.period))
            self.event("touchdown", team=team, robot=runner, score=dict(self.score))
            return self._ot_series_over()
        self.score[team] += 6
        if runner:
            self.stats[runner]["touchdowns"] += 1
        self.team_stats[team]["touchdowns"] += 1
        self.scoring.append(dict(k=self.k, team=team, kind="touchdown", robot=runner, period=self.period))
        self.event("touchdown", team=team, robot=runner, score=dict(self.score))
        self.clock_running = False
        self.try_team, self.try_pts, self.td_k = team, None, self.k
        self.try_dfouls = 0
        self._new_series(team, HALF_L - FC.TRY2)
        self.to_gain = HALF_L
        self.spot_y = 0.0
        self._enter_dead("touchdown", spot_s=READY_LONG_S)

    def _try_over(self, pts, why, team=None):
        scorer = self.try_team if team is None else team
        if pts and scorer is not None:
            self.score[scorer] += pts
            self.scoring.append(dict(k=self.k, team=scorer, kind="try", points=pts, period=self.period))
        tt = self.try_team or self.offense
        self.team_stats[tt]["tries"] += 1
        if pts and scorer == tt:
            self.team_stats[tt]["tries_good"] += 1
        self.event("try_over", team=tt, points=pts, why=why, score=dict(self.score))
        self.try_pts, self.try_team = None, None
        if self.ot is not None:
            return self._ot_series_over()
        self._kickoff(W.OTHER[tt])
        self._stop("score", team=scorer if pts else tt)

    def _safety(self, team):
        """team was responsible for the ball dead in its own end zone: 2 points to the other, who receives the kick."""
        o = W.OTHER[team]
        if self.try_pts is not None:
            return self._try_over(1, "safety_on_try", team=o)
        self.score[o] += 2
        self.team_stats[team]["safeties"] += 1
        self.scoring.append(dict(k=self.k, team=o, kind="safety", period=self.period))
        self.event("safety", team=o, score=dict(self.score))
        self.clock_running = False
        if self.ot is not None:
            return self._ot_series_over()
        self._kickoff(o)
        # no review after a safety (flagfootball exploit X1: conceding one on purpose to buy review time)

    def _foul_dead(self, team, why, robot, loss_of_down=False, first_down=False):
        """A foul that kills the ball at once (pre-snap; an illegal forward pass), enforced from the scrimmage line
        (5 yd; half the distance to the goal when shorter)."""
        self.team_stats[team]["penalties"] += 1
        if robot:
            self.stats[robot]["fouls"] += 1
        self.event("foul", team=team, why=why, robot=robot, down=self.down, kind="pre_snap" if self.state != "play"
                   else "live")
        self._last_min_stop()
        off = self.offense
        y = FOULS[why][0]
        if why == "delay_of_game" and team == off:          # AF-D16: refusal to play
            self.refusing[team] += 1
            if self.refusing[team] >= FC.REFUSAL_DELAYS:
                return self._refusal(team)
        if self.state == "play" and self.play and self.play["turnover"]:
            h = self.holder or (self.air or {}).get("thrower")
            self.state = "play_over"
            self.spot_y = hash_y(self.ball_pos()[1])
            self._roll_next = True
            if h:
                x = float(W.to_team(h[0], self.ball_pos()[:2])[0])
                return self._apply(self._spot_result(h, x, "foul"))
            return self._enter_dead("foul")
        presnap = self.state != "play"
        if self.try_pts is not None:
            if team == off and presnap:                       # the third offensive pre-snap foul ends the try
                self.delays += 1
                if self.delays >= DELAYS_PER_DOWN:
                    loss_of_down = True
            if team == off and loss_of_down:
                return self._try_over(0, "foul_" + why)
            if team != off:
                self.try_dfouls += 1
                if self.try_dfouls >= UNFAIR_FOULS:
                    self.event("unfair_tactics", team=team, awarded=2)
                    self.try_award = True
                    self._enter_dead("foul")
                    return
            if team != off:
                self.los = min(SPOT_MAX, self.los + min(y, 0.5 * (HALF_L - self.los)))
            else:
                self.los = self.los - min(y, 0.5 * (self.los + HALF_L))
            return self._enter_dead("foul")
        if team == off:
            self.los -= min(y, 0.5 * (self.los + HALF_L))
            if presnap:                                       # the third offensive pre-snap foul of a down costs it
                self.delays += 1
                if self.delays >= DELAYS_PER_DOWN:
                    self.delays = 0
                    loss_of_down = True
            if loss_of_down:
                self.down += 1
                if self.down > DOWNS:
                    self.event("turnover_on_downs", team=off)
                    self.team_stats[off]["turnovers"] += 1
                    return self._turnover_series(W.OTHER[off], -self.los)
            return self._enter_dead("foul")
        if HALF_L - self.los <= y + 1e-9:
            self.goal_dfouls += 1
            if self.goal_dfouls >= UNFAIR_FOULS:
                self.goal_dfouls = 0
                self.event("unfair_tactics", team=team, awarded="touchdown")
                self.td_award = off
                return self._enter_dead("foul")
        self.los = min(SPOT_MAX, self.los + min(y, 0.5 * (HALF_L - self.los)))
        if first_down or self.los >= self.to_gain - 1e-9:
            self.down = 1
            self.delays = 0
            self.to_gain = min(HALF_L, self.los + FC.TO_GAIN)
            self.team_stats[off]["first_downs"] += 1
            self.event("first_down", team=off, x=round(self.los, 2), by="penalty")
        return self._enter_dead("foul")

    def _refusal(self, team):
        """AF-D16 (NFL 17-1, a team refusing to play forfeits): the offence's REFUSAL_DELAYS-th delay of game in a row
        without a snap ends the match; the other team wins by FORFEIT_MARGIN points (the task's forfeit score)."""
        o = W.OTHER[team]
        self.score[o] = max(self.score[o], self.score[team] + FC.FORFEIT_MARGIN)
        self.state = "dead"
        self.event("refusal_to_play", team=team, delays=self.refusing[team], score=dict(self.score))
        self._finish("refusal_to_play", winner=o)

    # ------------------------------------------------------------------ the clock
    def _clock_restarts(self):
        return self.dead_why not in ("touchdown", "after_try", "safety", "kickoff", "field_goal", "try")

    def _last_min_stop(self):
        if self.period in (1, 2) and self.clock_s >= self.half_s - min(LAST_MIN_S, 0.2 * self.half_s):
            self.clock_running = False

    # ------------------------------------------------------------------ falls, injuries, piles
    def _fall_step(self, r):
        inj = self.injured[r]
        if inj:
            if (self.k - inj["k"]) * CONTROL_DT >= INJURED_MAX_S and self.state != "play":
                self.injured[r] = None
                self.event("back_on", robot=r)
            return
        if self.fallen[r] is None:
            if self._down(r):
                self.fallen[r] = self.k
                self.up_k[r] = None
                if self.prog[r]["type"] not in ("walk",):
                    self.prog[r] = dict(type="stand")
                self.stats[r]["falls"] += 1
                self.event("fall", robot=r)
            return
        up = self.up_k
        if self._standing(r):
            up[r] = self.k if up.get(r) is None else up[r]
            if (self.k - up[r]) * CONTROL_DT >= W.UP_HOLD_S - 1e-9:
                self.fallen[r] = None
                up[r] = None
                self.event("get_up", robot=r)
                return
        else:
            up[r] = None
        if (self.k - self.fallen[r]) * CONTROL_DT >= INJURED_S:
            self._take_off(r)

    def _take_off(self, r, why=None):
        """robot r to its team area: down INJURED_S (why None), or down beyond its side of the line at the snap (AF-D17,
        why "down_beyond_line": it sits out the down that snap starts)"""
        if self.holder == r:
            return
        self.stats[r]["injured"] += 1
        self.event("injured", robot=r, **({} if why is None else dict(why=why)))
        t = r[0]
        x_t = -0.5 * FC.TEAM_SIZE + 1.0 * (int(r[1:]) - 1)
        xw, yw = W.from_team(t, (x_t, -W.BENCH_Y))
        self.place(r, float(xw), float(yw), W.yaw_to_team(t, math.pi / 2))
        self.injured[r] = dict(k=self.k, served=self.state != "play" and why is None)

    def _unpile(self):
        """AF-D8: robots still down and touching another robot are lifted and placed upright UNPILE_GAP apart."""
        c = self.contacts
        d = self.d
        def near_opp(r):
            p = self.rob[r].xy(d)
            return any(float(np.hypot(*(self.rob[o].xy(d) - p))) <= UNPILE_NEAR_M for o in W.TEAM_ROBOTS[W.OTHER[r[0]]]
                       if o not in self.absent and not self.injured[o])
        lifted = [r for r in W.ROBOTS if r not in self.absent and not self.injured[r] and self.fallen[r] is not None
                  and (c.touch_any.get(r) or near_opp(r))]
        if not lifted:
            return
        placed = {r: self.rob[r].xy(d) for r in W.ROBOTS if r not in self.absent and not self.injured[r]
                  and r not in lifted}
        gap = 2 * W.ROBOT_R + FC.UNPILE_GAP
        lim_x, lim_y = END_X + 0.5, HALF_W + 0.5
        for r in lifted:
            p0 = self.rob[r].xy(d)
            spot = None
            for ring in range(0, 20):
                for j in range(max(1, 8 * ring)):
                    a = 2 * math.pi * j / max(1, 8 * ring)
                    p = p0 + 0.25 * ring * np.array([math.cos(a), math.sin(a)])
                    if abs(p[0]) > lim_x or abs(p[1]) > lim_y:
                        continue
                    if all(float(np.hypot(*(p - q))) >= gap for q in placed.values()):
                        spot = p
                        break
                if spot is not None:
                    break
            if spot is None:
                spot = p0
            self.place(r, float(spot[0]), float(spot[1]), self.rob[r].yaw(d))
            placed[r] = np.asarray(spot, float)
        self.event("unpile", robots=list(lifted))

    # ------------------------------------------------------------------ periods, units, the end
    def _period_over(self):
        if self.period in (1, 2):
            return self.clock_s >= self.half_s and self.try_team is None and self.try_pts is None
        return False

    def _period_end(self):
        if self.period == 1:
            self.period = 2
            self.clock_s, self.clock_running = 0.0, False
            self.event("half_time", score=dict(self.score))
            self._kickoff(W.OTHER[self.half_first])
            self.dead_why = "half_time"
            return self._stop("half_time")
        if self.score["A"] != self.score["B"]:
            w = "A" if self.score["A"] > self.score["B"] else "B"
            return self._finish("regulation", winner=w)
        if self.draws:
            return self._finish("regulation", draw=True)
        return self._start_ot()

    def _start_ot(self):
        self.ot = dict(order=[self.first, W.OTHER[self.first]], i=0, base=dict(self.score), tries=0)
        self.period = "ot"
        self.clock_running = False
        self.event("overtime")
        self._ot_begin_series()
        return self._stop("overtime")

    def _ot_begin_series(self):
        o = self.ot
        team = o["order"][o["i"] % 2]
        self.try_team, self.try_pts = None, None
        if self.period == "ot":
            self._new_series(team, FC.OT_START)
            self.spot_y = 0.0
        else:
            self._new_series(team, HALF_L - FC.TRY2)
            self.try_team, self.try_pts, self.td_k = team, 2, self.k
            self.to_gain = HALF_L
            self.spot_y = 0.0
        self.formation()
        self._enter_dead("overtime", spot_s=READY_LONG_S)

    def _ot_series_over(self):
        o = self.ot
        self.try_pts, self.try_team = None, None
        o["i"] += 1
        if o["i"] % 2 == 0:
            if self.score["A"] != self.score["B"]:
                w = "A" if self.score["A"] > self.score["B"] else "B"
                return self._finish("overtime" if self.period == "ot" else "overtime_tries", winner=w)
            if self.period == "ot":
                self.period = "ot_try"
            else:
                o["tries"] += 1
                if o["tries"] >= OT_TRY_ROUNDS:
                    t0 = getattr(self, "toss_team", "A")   # SEATVAR: the seat's team (the coin's side by role)
                    w = t0 if self.rng.random() < 0.5 else W.OTHER[t0]
                    return self._finish("coin_toss", winner=w)
        self._ot_begin_series()
        self._stop("overtime_series")

    def _stop(self, kind, **info):
        self.stopped = dict(kind=kind, k=self.k, score=dict(self.score), **info)
        self.stops.append(dict(self.stopped))
        self.review_hist = list(self.hist)
        self.event("stoppage", kind=kind, score=dict(self.score))

    def _finish(self, how, winner=None, draw=False):
        self.done = True
        self.winner = None if draw else winner
        self.end_reason = how
        self.stops.append(dict(kind="full_time", k=self.k, score=dict(self.score)))
        self.review_hist = list(self.hist)
        self.event("full_time", score=dict(self.score), winner=self.winner, how=how)

    def resume(self):
        self.stopped = None

    # ------------------------------------------------------------------ what the officials tell a team
    def referee(self, team):
        o = W.OTHER[team]
        off = self.offense
        conv = lambda x: float(W.to_team(team, W.from_team(off, (x, 0.0)))[0])  # noqa: E731
        play_clock = None
        if self.state == "ready":
            play_clock = round(max(0.0, FC.PLAY_CLOCK_S - (self.k - self.ready_k0) * CONTROL_DT), 2)
        spot = None
        if self.state in ("dead", "ready"):
            s = W.to_team(team, self.ball_spot)
            spot = [round(float(s[0]), 3), round(float(s[1]), 3)]
        kicks = []
        if self.state == "ready" and off == team and self.try_team is None and self.try_pts is None and \
                not self._period_over() and not self.stopped and not self.done:
            if self.period in (1, 2):
                kicks.append("punt")
            if self.los >= FC.FG_RANGE - 1e-6:
                kicks.append("field_goal")
        try_opts = [1, 2] if (self.try_team == team and self.try_pts is None and self.state in ("dead", "ready")
                              and not (self.ot is not None and self.period == "ot_try")) else []
        lp = None
        if self.last_play:
            lp = dict(self.last_play)
            if lp.get("team") in W.TEAMS:
                if lp.get("x") is not None and lp["team"] != team:
                    lp["x"] = -lp["x"]
                lp["team"] = "us" if lp["team"] == team else "them"
        return dict(score={"us": self.score[team], "them": self.score[o]}, period=self.period,
                    clock_s=round(self.clock_s, 2), clock_left_s=round(max(0.0, self.half_s - self.clock_s), 2)
                    if self.period in (1, 2) else None, clock_running=self.clock_running, state=self.state,
                    possession="us" if off == team else "them", down=self.down,
                    scrimmage_x=round(conv(self.los), 3), to_gain_x=round(conv(self.to_gain), 3),
                    distance_m=round(self.to_gain - self.los, 3), goal_to_go=self.to_gain >= HALF_L - 1e-9,
                    ready_in_s=round(max(0.0, (self.ready_k - self.k) * CONTROL_DT), 2) if self.state == "dead" else None,
                    play_clock_s=play_clock, ball_spot=spot, kick_options=kicks, try_options=try_opts,
                    try_points=self.try_pts, delays_this_down=self.delays,
                    flags_on_play=len(self.flags) if self.state == "play" else 0, last_play=lp,
                    injured=[("us" if r[0] == team else "them") + r[1:] for r in W.ROBOTS if self.injured[r]],
                    overtime=None if self.ot is None else dict(stage=self.period, series=self.ot["i"]))
