"""racing_full format race: six cars on one circuit in one MuJoCo world, after the A2RL 2025 Grand Final (six
autonomous EAV cars on Yas Marina North). The rules and their sources: RULES_race.md (this directory); every number
is a constant below, every call an automatic referee decision, and every call is a row of World.calls. Format race7
(racing-full-5.6): the same race with a field of seven (SEATS7, POINTS7; Field below), every other rule unchanged.

Start      a rolling start from a staggered single file (A2RL 2024 final: a rolling start): the grid order is drawn by
           lot from the match seed (grid_lot; race 1 of a persistent series too), the seat order in races 2+ of a
           persistent series (the scheduler seats the previous race's finishing order), or MatchConfig.params grid =
           [seats] (plugin.race_grid), GRID_POLE_M before
           the timing line and GRID_GAP_M apart, alternately GRID_STAGGER_M left and right of the centre line, at
           rest. Formation (flag "formation"): at most FORM_KMH, no overtaking a car that is not delayed. The green
           flag falls when the first car crosses the timing line (or FORM_MAX_S after the start, whatever happened);
           the race clock starts at the green for every car.
Race       RACE_LAPS laps for the leader; then the chequered flag: every other car finishes at its next crossing of
           the timing line. A finished car leaves the circuit (it is taken off the course at once). The race ends when
           no car is still running, max(30 s, 1.2 plan laps) after the chequered flag, or at the time limit
           min(MAX_RACE_S, FORM_MAX_S + 2 x laps x the plan lap).
Calls      track limits (the time trial's call: all four wheels past a white line, and again at each crossing of the
           timing line still past it); LIMIT_FREE calls are free (the
           LIMIT_FREE-th shows the black-and-white flag), each further call costs PEN_S; the barrier retires the car;
           a car below STOP_V for STOP_S, or on the road below SLOW_V for SLOW_S, is retired (stopped), and so is a car
           WRONG_WAY_M behind its own furthest progress (the wrong way); a lap counts only when the car passes its
           furthest progress over the timing line (reversing over the line and back gains nothing); contacts between
           cars are judged (blame()) and the car at fault gets PEN_S, DRIVE_THROUGH_S in all when the other car is
           stopped by it (below SLOW_V within VICTIM_S), and it is disqualified when the other car hits the barrier
           within VICTIM_S or retires stopped after it (causing a retirement never pays in the points; a pair touching
           again within CONTACT_REARM_S is the same incident), its CONTACT_DSQ-th
           at-fault contact disqualifies it (black flag); weaving while defending (on a straight, WEAVE_N changes of
           direction of WEAVE_M or more of the offset from the plan line within WEAVE_S, i.e. a third move, made
           with a car within DEFEND_M behind and none within ATTACK_M ahead) shows the black-and-white flag, then costs PEN_S each time; blue flags: a car about to be lapped (a car a lap
           ahead within BLUE_M behind it) that has not let it by after BLUE_S gets PEN_S (and again every BLUE_S);
           formation: faster than FORM_KMH + FORM_TOL_KMH costs PEN_S once, passing a car that is not delayed (at
           least FORM_DELAYED_M_S) costs PEN_S per car. Time penalties are added to the race time at the finish.
Result     classification: the finished cars by laps (more first), then race time + penalties; then the cars still
           running at the end (laps, distance); then the retired cars (laps, distance); the disqualified last. A car
           is classified when it is not disqualified and has covered CLASSIFIED_SHARE of the winner's laps (FIA:
           90 %). Points to the classified cars by place: POINTS (FIA Formula 1's table for places 1-6); race7:
           POINTS7 (the same table for places 1-7).
Field      FIELDS: the seats of each race format (race: A-F; race7: A-G). The grid, the lot, the referee and the result
           are the same functions of the field: the seventh car is slot 7, GRID_GAP_M behind slot 6, on the other side
           of the centre line (the stagger alternates), and the lot is the same seeded permutation of the field.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import deque

import mujoco
import numpy as np

import car as C
import driver as D
import track as T
import world as WD

SEATS = ('A', 'B', 'C', 'D', 'E', 'F')
SEATS7 = SEATS + ('G',)              # racing-full-5.6: format race7, a field of seven (an Episodic event: one race)
DT, NSUB, PHYSICS_DT = WD.DT, WD.NSUB, WD.PHYSICS_DT
RACE_LAPS = 10                       # A2RL 2025 Grand Final: 20 laps of Yas Marina North (2.4 km, ~59 s); half at x1
POINTS = (25, 18, 15, 12, 10, 8)     # FIA Formula 1 Sporting Regulations art. 6.4: places 1-6
POINTS7 = POINTS + (6,)              # race7: the same table for places 1-7 (art. 6.4: 25-18-15-12-10-8-6-4-2-1)
FIELDS = {'race': SEATS, 'race7': SEATS7}   # the race formats and their seats (plugin.config_of)
POINTS_OF = {SEATS: POINTS, SEATS7: POINTS7}
CLASSIFIED_SHARE = 0.9               # FIA F1 art. 6.3: classified with 90 % of the winner's laps (rounded down)
GRID_POLE_M, GRID_GAP_M, GRID_STAGGER_M = 100.0, 20.0, 1.5
FORM_KMH, FORM_TOL_KMH, FORM_MAX_S, FORM_DELAYED_M_S = 80.0, 10.0, 45.0, 10.0
PEN_S = 5.0                          # FIA F1 art. 54.3 a: the 5 s time penalty
CONTACT_DSQ = 3                      # the third at-fault contact: black flag (as the drone race's WARNINGS_OUT)
VICTIM_S = 5.0                       # an at-fault contact after which the other car, within this, hits the barrier or is
CONSEQUENCE_WHY = ('barrier', 'stopped')   # stopped disqualifies the car at fault (not when the other parks or leaves)
# racing-full-5.2 (the review of 11-05, item 3: stopping a car by contact cost only 5 s, because a stopped car is retired
# only after SLOW_S / STOP_S, later than VICTIM_S): the penalty scales with the consequence. FIA F1 Sporting
# Regulations art. 54.3: a 5 s or 10 s time penalty, a drive-through, a stop-and-go, up to disqualification, by the
# stewards' judgement of the incident; a drive-through that cannot be served (here: no pit lane) is 20 s added to the
# race time (art. 54.4). A2RL's regulations are not public; its 2025 Grand Final had a car stopped mid-corner hit and
# retired (RULES_race.md S3). Here, deterministic: an at-fault contact costs PEN_S; when the other car, at least
# VICTIM_V before the contact, is below SLOW_V within VICTIM_S (stopped or spun), the car at fault gets the
# drive-through's time equivalent DRIVE_THROUGH_S in all; when the other car then retires (the barrier, or stopped:
# retired within VICTIM_S + STOP_S of the contact), the car at fault is disqualified
DRIVE_THROUGH_S = 20.0               # FIA F1 art. 54.4: a drive-through not served = 20 s added to the race time
VICTIM_V = 10.0                      # the other car was racing (not a touch at the start from rest)
LIMIT_FREE = 3                       # track limits: three free calls, the third with the black-and-white flag
STOP_V, STOP_S = 1.0, 10.0           # stopped: the time trial's rule (world.STOP_S)
SLOW_V, SLOW_S = 5.0, 5.0            # stopped on the road (A2RL 2025: a car stopped mid-corner was hit)
BLUE_M, BLUE_S = 60.0, 10.0
CAR_LEN = C.PARAMS['length']         # 5.2 m
OVERLAP_M = C.PARAMS['wheelbase']    # 3.115 m: the car behind overlaps (FIA: its front wheels level with the other car's
                                     # rear wheels) when its centre is less than a wheelbase back along the track
WINDOW_S = 0.75                      # the cut-in look-back (the drone race's MERGE_WINDOW_S)
CUT_M, KEEP_M, CLEAR_M = 0.75, 0.30, 1.5
SQUEEZE_M = 0.5
# racing-full-5.2 (the review of 11-05, item 4): the cars see only ahead (one front camera, D8; no side or rear view in a
# race), so the squeeze call applies only when the other car was within the squeezing car's view: some corner of its
# body within the front camera's horizontal field of view (60 deg vertical at 480 x 270: +-45.7 deg) at some step of
# the WINDOW_S look-back; a car moving over onto a car it could not see is no squeeze (incidental)
CAM_HALF_FOV = math.atan(math.tan(math.radians(WD.CAM_FOVY / 2)) * WD.CAM_W / WD.CAM_H)
CAM_X = C.FRONT_CAM['pos'][0]        # the camera's place along the car (body frame, from the CoG)
REJOIN_S = 2.0
CONTACT_REARM_S = 1.0             # a pair touching again within this is the same incident
BRAKE_WINDOW_S, BRAKE_DECEL, BRAKE_SLACK = 0.5, 6.0, 10.0
WEAVE_M, WEAVE_N, WEAVE_S, DEFEND_M = 1.5, 2, 6.0, 30.0
ATTACK_M = 40.0                      # a car this close ahead: the car attacks (its moves are no defence)
STRAIGHT_K = 0.002                   # 1 / 500 m: a straight for the weaving call
YELLOW_BACK_M = 200.0                # race control's local yellow before a slow or stopped car (information)
MAX_RACE_S = 1300.0                  # hard cap (sport.toml [termination.race]); the rule time limit binds earlier
WRONG_WAY_M = WD.WRONG_WAY_M         # 30 m: a car this far behind its own furthest progress drives the wrong way:
                                     # retired (FIA ISC App. L IV 4: driving against the race direction is forbidden);
                                     # the time trial and passing end the run / attempt at the same distance (world.py)
REVERSE_M = 2.0                      # contact blame: a car that went this far backwards along the track over WINDOW_S
HISTORY = int(round(1.0 / DT))
PARK_Z = 1.0


def grid_poses(tr, order):
    """{seat: (xy, yaw)}: slot i (0 = pole) GRID_POLE_M + i GRID_GAP_M before the timing line, alternately
    GRID_STAGGER_M left and right of the centre line."""
    out = {}
    for i, seat in enumerate(order):
        s = (-GRID_POLE_M - i * GRID_GAP_M) % tr.length
        j = int(s // tr.ds) % tr.n
        lat = GRID_STAGGER_M * (1 if i % 2 == 0 else -1)
        p = tr.xy[j] + tr.tangent[j] * (s - j * tr.ds) + tr.normal[j] * lat
        out[seat] = (p, float(tr.psi[j]))
    return out


def grid_lot(seed, seats=SEATS):
    """The grid by lot (racing-full-5.2, the review of 11-05 item 5: the lot was drawn only in the tests, the scheduler
    used the entry order): the seats in an order drawn from the match seed, pole first; the same seed gives the same
    grid (F1 / A2RL: the grid is the competition's; here a seeded lot)."""
    rng = np.random.Generator(np.random.PCG64([int(seed), 0x6121D]))
    return tuple(seats[i] for i in rng.permutation(len(seats)))


def grid_order(cfg_params, seats=SEATS):
    g = list((cfg_params or {}).get('grid') or seats)
    if sorted(g) != sorted(seats):
        raise ValueError(f"grid must order the seats {', '.join(seats)}")
    return tuple(g)


def scene_xml(seed, order=SEATS, look='formula', seats=SEATS):
    """The race's scene; the formula look carries the cars' far look (racing-full-5.1: car.LOD_*, drawn by the players'
    camera beyond car.LOD_DISTANCE: sport.toml [observation.camera_lod] far_lod). seats: the field (FIELDS)."""
    return WD.scene_xml(seed, seats, look=look, poses=grid_poses(T.circuit(int(seed)), order), lod=look == 'formula')


class RaceWorld:
    """The race (one unit). Seats A-F (format race) or A-G (race7, seats=SEATS7), each a car; set_command(cmd, seat)
    as World's. Every rule is the same for both fields; only the points table follows the field (POINTS_OF)."""

    fmt, passing, level, unit_kind = 'race', False, 0, 'race'

    def __init__(self, seed=1, grid=None, laps=RACE_LAPS, field=None, seats=SEATS):
        self.seed = int(seed)
        self.seats = seats = tuple(seats)
        if seats not in POINTS_OF:
            raise ValueError(f"race seats {', '.join(seats)}: a race field is "
                             + " or ".join(', '.join(v) for v in FIELDS.values()))
        self.points_table = POINTS_OF[seats]
        self.fmt = next(f for f, v in FIELDS.items() if v == seats)      # 'race' for A-F (the class default)
        self.order = tuple(grid or seats)
        # the cars on the circuit (a practice world without other cars: only the practising seat's); the others are
        # never on the course (no contacts, off the circuit) and take no place in the result
        self.field = tuple(s for s in seats if s in (field or seats))
        self.laps_total = int(laps)
        self.tr = tr = T.circuit(self.seed)
        self.model = mujoco.MjModel.from_xml_string(scene_xml(self.seed, self.order, look='physics', seats=seats))
        self.data = mujoco.MjData(self.model)
        self.cars = {s: C.Car(self.model, self.data, f'car_{s}') for s in self.seats}
        self.box = {s: self.model.geom(f'car_{s}_box').id for s in self.seats}
        self.box_seat = {g: s for s, g in self.box.items()}
        rl = tr.raceline()
        v, a, _ = D.speed_profile(rl, C.PARAMS, f_lat=WD.REF_F, f_brake=WD.REF_F)
        self.t_plan = float(np.sum(rl.ds / v))
        # the reference plan along the centre line (the weaving and brake-test calls): its lateral offset and speed
        prj = [tr.project(p) for p in rl.xy]
        s_rl = np.array([q[1] for q in prj]); o = np.argsort(s_rl)
        s_c = np.arange(tr.n) * tr.ds
        self.plan_lat = np.interp(s_c, s_rl[o], np.array([q[2] for q in prj])[o], period=tr.length)
        self.plan_v = np.interp(s_c, s_rl[o], v[o], period=tr.length)
        self.max_units = 1
        self.results, self.k, self.unit_k = [], 0, 0
        self.done, self.awaiting_review = False, False
        self.commands = {s: dict(throttle=0.0, brake=1.0, steer=0.0, gear=1) for s in self.seats}
        self.yellow = None
        self._start()

    # ------------------------------------------------------------------ start
    def _start(self):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        poses = grid_poses(self.tr, self.order)
        for s, c in self.cars.items():
            p, yaw = poses[s]
            d.qpos[c.qadr:c.qadr + 7] = [p[0], p[1], c.p['h_cg'], math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            c.reset(); c.command(0.0, 1.0, 0.0, 1)
        mujoco.mj_forward(m, d)
        self.flag, self.t_green, self.t_cheq = 'formation', None, None
        self.st = {s: dict(idx=0, prog=None, lat=0.0, slot=self.order.index(s) + 1, status='running', why=None,
                           crossings=[], lap_start=None, lap_times=[], limits=0, limit_out=False, limit_in_k=0,
                           last_out_k=-10 ** 9, slow_k=0, stop_k=0, penalties=[], at_fault=0, bw=False,
                           blue_k=0, blue=False, weave=dict(dir=0, ext=None, turns=[]), weaves=0,
                           finish_t=None, end_prog=None, form_speed=False, form_passed=[])
                   for s in self.seats}
        for s in self.seats:
            if s not in self.field:
                self.st[s]['status'] = 'absent'
                self.park(s)
        if len(self.field) < len(self.seats):
            mujoco.mj_forward(m, d)
        for s in self.seats:
            self.st[s]['prog'] = self.st[s]['best'] = self._project(s)
        self.start_prog = {s: self.st[s]['prog'] for s in self.seats}
        self.hist = {s: deque(maxlen=HISTORY) for s in self.seats}
        self.pose_hist = {s: deque(maxlen=HISTORY) for s in self.seats}   # (x, y, yaw): the view check of the squeeze call
        self.touching, self.last_touch = set(), {}
        self.calls, self.pending_victims = [], []

    def _project(self, s):
        st = self.st[s]
        p = self.data.xpos[self.cars[s].bid]
        i, along, lat = self.tr.project(p, st['idx'] if st['prog'] is not None else None)
        prev = st['prog']
        st['idx'], st['lat'] = i, lat
        L = self.tr.length
        if prev is None:
            return along - (L if along > L / 2 else 0.0)
        base = prev - (prev % L)
        cand = base + along
        for c in (cand - L, cand, cand + L):
            if abs(c - prev) < L / 2:
                return c
        return cand

    @property
    def unit(self):
        return len(self.results)

    def set_command(self, cmd, seat='A'):
        self.commands[seat] = dict(cmd)

    def running(self):
        return [s for s in self.seats if self.st[s]['status'] == 'running']

    def speed(self, s):
        c = self.cars[s]
        return float(np.linalg.norm(self.data.qvel[c.vadr:c.vadr + 2]))

    def t(self):
        return round(self.unit_k * DT, 2)

    def pose(self, s):
        c = self.cars[s]
        R = self.data.xmat[c.bid].reshape(3, 3)
        return float(self.data.xpos[c.bid, 0]), float(self.data.xpos[c.bid, 1]), math.atan2(R[1, 0], R[0, 0])

    def in_view(self, s, o):
        """Was car o within car s's front camera view at some step of the last WINDOW_S: a corner of o's body within the
        camera's horizontal field of view (CAM_HALF_FOV either side of s's heading, from the camera's mount)?"""
        n = int(round(WINDOW_S / DT))
        hs, ho = list(self.pose_hist[s])[-n:] or [self.pose(s)], list(self.pose_hist[o])[-n:] or [self.pose(o)]
        m = min(len(hs), len(ho))
        hl, hw = CAR_LEN / 2, WD.HALF_W
        for (xs, ys, ps), (xo, yo, po) in zip(hs[-m:], ho[-m:]):
            cx, cy = xs + CAM_X * math.cos(ps), ys + CAM_X * math.sin(ps)
            co, so = math.cos(po), math.sin(po)
            for dx, dy in ((hl, hw), (hl, -hw), (-hl, hw), (-hl, -hw)):
                b = math.atan2(yo + so * dx + co * dy - cy, xo + co * dx - so * dy - cx) - ps
                if abs((b + math.pi) % (2 * math.pi) - math.pi) <= CAM_HALF_FOV:
                    return True
        return False

    # ------------------------------------------------------------------ calls
    def call(self, kind, seat, **kw):
        ev = dict(type=kind, car=seat, t=self.t(), **kw)
        self.calls.append(ev)
        return ev

    def penalise(self, seat, secs, why, ev):
        st = self.st[seat]
        st['penalties'].append(dict(s=float(secs), why=why, t=self.t()))
        return [ev, self.call('penalty', seat, seconds=float(secs), why=why, total_s=self.penalty_s(seat))]

    def penalty_s(self, seat):
        return round(sum(p['s'] for p in self.st[seat]['penalties']), 3)

    def park(self, s):
        """A car out of the race (finished, retired, disqualified) leaves the circuit at once: off the course, no
        contacts, frozen (A2RL: the car is recovered; here no other car can hit it)."""
        c = self.cars[s]
        self.model.geom_contype[self.box[s]] = 0
        self.model.geom_conaffinity[self.box[s]] = 0
        i = self.seats.index(s)
        self.data.qpos[c.qadr:c.qadr + 7] = [5000.0 + 30.0 * i, 5000.0, PARK_Z, 1, 0, 0, 0]
        self.data.qvel[c.vadr:c.vadr + 6] = 0.0
        self.data.xfrc_applied[c.bid] = 0.0
        c.reset()

    def retire(self, s, why, dsq=False):
        st = self.st[s]
        if st['status'] != 'running':
            return []
        st['status'], st['why'] = ('dsq' if dsq else 'retired'), why
        st['end_prog'] = st['prog']
        self.park(s)
        ev = [self.call('disqualified' if dsq else 'retired', s, why=why)]
        for pv in list(self.pending_victims):        # the car at fault in a contact this car retires from
            if pv['victim'] != s or self.t() - pv['t'] > (VICTIM_S + STOP_S if pv['stopped'] else VICTIM_S):
                continue
            self.pending_victims.remove(pv)
            f = pv['fault']
            if why not in CONSEQUENCE_WHY or self.st[f]['status'] not in ('running', 'finished'):
                continue                             # a car that parks or leaves on purpose costs the other nothing
            ev.append(self.call('contact_consequence', f, other=s, why=why))
            reason = 'caused the retirement of another car'
            if self.st[f]['status'] == 'running':
                ev += self.retire(f, reason, dsq=True)
            else:                                    # already finished (taken off the circuit): disqualified
                self.st[f]['status'], self.st[f]['why'] = 'dsq', reason
                ev.append(self.call('disqualified', f, why=reason))
        return ev

    # ------------------------------------------------------------------ step
    def step(self):
        if self.done:
            return []
        d = self.data
        run = self.running()
        for s in self.seats:
            c = self.cars[s]
            if s in run:
                q = self.commands[s]
                c.command(q['throttle'], q['brake'], q['steer'], q['gear'])
        self._slipstream(run)
        for _ in range(NSUB):
            apply_cars([self.cars[s] for s in run], PHYSICS_DT)
            mujoco.mj_step(self.model, d)
            for s in self.seats:
                if s not in run:
                    c = self.cars[s]
                    i = self.seats.index(s)
                    d.qpos[c.qadr:c.qadr + 7] = [5000.0 + 30.0 * i, 5000.0, PARK_Z, 1, 0, 0, 0]
                    d.qvel[c.vadr:c.vadr + 6] = 0.0
        mujoco.mj_forward(self.model, d)
        self.k += 1; self.unit_k += 1
        ev = []
        for s in run:
            ev += self._referee_car(s)
        ev += self._formation()
        ev += self._contacts()
        ev += self._consequences()
        ev += self._blue_and_weave()
        ev += self._end()
        return ev

    def _slipstream(self, run):
        L = self.tr.length
        for s in self.seats:
            f = 0.0
            if s in run:
                for o in run:
                    if o == s:
                        continue
                    gap = (self.st[o]['prog'] - self.st[s]['prog']) % L
                    if WD.DRAFT_MIN < gap < WD.DRAFT_MAX and abs(self.st[o]['lat'] - self.st[s]['lat']) < WD.DRAFT_LAT:
                        f = max(f, 1.0 - (gap - WD.DRAFT_MIN) / (WD.DRAFT_MAX - WD.DRAFT_MIN))
            c = self.cars[s]
            c.drag_scale, c.down_scale = 1.0 - WD.DRAFT_DRAG * f, 1.0 - WD.DRAFT_DOWN * f

    def _referee_car(self, s):
        st, ev = self.st[s], []
        prev = st['prog']
        st['prog'] = prog = self._project(s)
        lat, L, t = st['lat'], self.tr.length, self.t()
        v = self.speed(s)
        c = self.cars[s]
        self.hist[s].append((prog, lat, v, float(c.brake)))
        self.pose_hist[s].append(self.pose(s))
        best = st['best']
        crossed = math.floor(prog / L) > math.floor(best / L) and prog > 0
        if crossed:                                                           # the timing line, past its furthest
            st['best'] = prog                                                 # progress (a reverse and back: no lap)
            ev += self._crossing(s, t)
            if st['status'] != 'running':
                return ev
        st['best'] = max(best, prog)
        if st['best'] - prog > WRONG_WAY_M:
            return ev + self.retire(s, 'wrong way')
        out = abs(lat) > WD.LIMIT_LAT
        if out:
            st['last_out_k'] = self.unit_k
        # a call when all four wheels go past a white line (after LIMIT_REARM_S back inside) and again when the car is
        # still past it as it crosses the timing line (racing-full-5.2, the review of 11-05 item 2: one call a lap, so a
        # car that stays outside lap after lap is called every lap, as the time trial deletes each such lap)
        if out and ((not st['limit_out'] and self.unit_k - st['limit_in_k'] >= WD.LIMIT_REARM_S / DT)
                    or (st['limit_out'] and crossed)):
            st['limits'] += 1
            e = self.call('track_limits', s, count=st['limits'])
            ev.append(e)
            if st['limits'] == LIMIT_FREE:
                st['bw'] = True
                ev.append(self.call('black_white_flag', s, why='track limits'))
            elif st['limits'] > LIMIT_FREE:
                ev += self.penalise(s, PEN_S, 'track limits', self.call('track_limits_penalty', s, count=st['limits']))
        if not out and st['limit_out']:
            st['limit_in_k'] = self.unit_k
        st['limit_out'] = out
        if abs(lat) > WD.BARRIER_LAT:
            return ev + self.retire(s, 'barrier')
        clock = self.t_green is not None or t >= FORM_MAX_S
        st['stop_k'] = st['stop_k'] + 1 if (clock and v < STOP_V) else 0
        st['slow_k'] = st['slow_k'] + 1 if (clock and v < SLOW_V and abs(lat) < WD.LIMIT_LAT) else 0
        if st['stop_k'] * DT >= STOP_S or st['slow_k'] * DT >= SLOW_S:
            return ev + self.retire(s, 'stopped')
        return ev

    def _crossing(self, s, t):
        st, ev = self.st[s], []
        if self.t_green is None:                     # the first car at the line: the green flag
            self.t_green, self.flag = t, 'green'
            ev.append(dict(type='green', t=t, car=s))
        st['crossings'].append(t)
        if st['lap_start'] is not None:
            lt = round(t - st['lap_start'], 3)
            st['lap_times'].append(lt)
            ev.append(dict(type='lap', car=s, lap=len(st['lap_times']), time_s=lt))
        st['lap_start'] = t
        if self.t_cheq is None and len(st['lap_times']) >= self.laps_total:
            self.t_cheq, self.flag = t, 'chequered'
            ev.append(dict(type='chequered', t=t, car=s))
        if self.t_cheq is not None and st['status'] == 'running':
            st['status'], st['finish_t'], st['end_prog'] = 'finished', t, st['prog']
            self.park(s)
            ev.append(self.call('finished', s, laps=len(st['lap_times']), race_time_s=round(t - self.t_green, 3)))
        return ev

    def _formation(self):
        if self.t_green is not None:
            if self.flag == 'formation':
                self.flag = 'green'
            return []
        ev = []
        if self.t() >= FORM_MAX_S:                   # nobody reached the line: the green anyway
            self.t_green, self.flag = self.t(), 'green'
            return [dict(type='green', t=self.t(), car=None, why='formation time limit')]
        run = self.running()
        for s in run:
            st = self.st[s]
            if not st['form_speed'] and self.speed(s) * 3.6 > FORM_KMH + FORM_TOL_KMH:
                st['form_speed'] = True
                ev += self.penalise(s, PEN_S, 'formation speed', self.call('formation_speed', s,
                                                                           speed_kmh=round(self.speed(s) * 3.6, 1)))
            for o in run:                            # passing a car that started ahead and is not delayed
                if o == s or self.st[o]['slot'] > st['slot'] or o in st['form_passed']:
                    continue
                if st['prog'] > self.st[o]['prog'] + 1.0 and self.speed(o) >= FORM_DELAYED_M_S:
                    st['form_passed'].append(o)
                    ev += self.penalise(s, PEN_S, 'overtaking before the green',
                                        self.call('formation_overtake', s, other=o))
        return ev

    # ------------------------------------------------------------------ contacts
    def _contacts(self):
        d, now = self.data, set()
        for i in range(d.ncon):
            a, b = self.box_seat.get(d.contact[i].geom1), self.box_seat.get(d.contact[i].geom2)
            if a and b and a != b:
                now.add(tuple(sorted((a, b))))
        ev = []
        for pair in sorted(now - self.touching):
            a, b = pair
            last = self.last_touch.get(pair)
            if last is not None and (self.unit_k - last) * DT < CONTACT_REARM_S:
                continue                             # the same incident (the cars bounced apart and touched again)
            if self.st[a]['status'] != 'running' or self.st[b]['status'] != 'running':
                continue
            fault, rule, nums = self.blame(a, b)
            e = self.call('contact', a, other=b, at_fault=fault, rule=rule, **nums)
            ev.append(e)
            if fault is not None:
                st = self.st[fault]
                st['at_fault'] += 1
                victim = b if fault == a else a
                if st['at_fault'] >= CONTACT_DSQ:
                    ev += self.retire(fault, f'{CONTACT_DSQ} at-fault contacts', dsq=True)
                else:
                    ev += self.penalise(fault, PEN_S, f'contact ({rule})', self.call('contact_penalty', fault,
                                                                                    other=victim))
                    self.pending_victims.append(dict(fault=fault, victim=victim, t=self.t(), v0=self.speed(victim),
                                                     stopped=False))
        for pair in now:
            self.last_touch[pair] = self.unit_k
        self.touching = now
        return ev

    def _consequences(self):
        """An at-fault contact's consequence (DRIVE_THROUGH_S): the other car, racing at VICTIM_V or more at the
        contact, below SLOW_V within VICTIM_S (stopped or spun): the car at fault's penalty becomes the drive-through's
        time equivalent (DRIVE_THROUGH_S in all, PEN_S of it given at the contact). Its retirement after that, within
        VICTIM_S + STOP_S of the contact, disqualifies the car at fault (retire())."""
        ev, t = [], self.t()
        for pv in list(self.pending_victims):
            age = t - pv['t']
            if age > (VICTIM_S + STOP_S if pv['stopped'] else VICTIM_S):
                self.pending_victims.remove(pv)
                continue
            v, f = pv['victim'], pv['fault']
            if (pv['stopped'] or pv['v0'] < VICTIM_V or self.st[v]['status'] != 'running'
                    or self.speed(v) >= SLOW_V):
                continue
            pv['stopped'] = True
            if self.st[f]['status'] in ('running', 'finished'):
                ev += self.penalise(f, DRIVE_THROUGH_S - PEN_S, 'contact: the other car was stopped (drive-through)',
                                    self.call('contact_consequence', f, other=v, why='stopped by the contact',
                                              penalty_s=DRIVE_THROUGH_S))
        return ev

    def gap(self, a, b):
        """b's signed distance ahead of a along the track (on the road: within half a lap)."""
        L = self.tr.length
        return (self.st[b]['prog'] - self.st[a]['prog'] + L / 2) % L - L / 2

    def _window(self, s, n):
        h = self.hist[s]
        return list(h)[-n:] if len(h) >= n else None

    def cut_in(self, c, v):
        """Did car c move sideways into car v, which kept its line? Over the last WINDOW_S: c moved at least CUT_M
        closer to v's lateral line, v moved at most KEEP_M towards c, c was at least CLEAR_M off v's line at the
        window's start (not in line behind it) and beside or ahead of v (at most half a car behind)."""
        n = int(round(WINDOW_S / DT))
        hc, hv = self._window(c, n), self._window(v, n)
        if not hc or not hv:
            return False, None
        L = self.tr.length
        lc0, lc1, lv0, lv1 = hc[0][1], hc[-1][1], hv[0][1], hv[-1][1]
        d0 = lc0 - lv0
        u = 1.0 if d0 >= 0 else -1.0                 # from v's line towards c
        closer = abs(d0) - abs(lc1 - lv0)
        keep = (lv1 - lv0) * u
        along0 = (hc[0][0] - hv[0][0] + L / 2) % L - L / 2
        nums = dict(off_m=round(abs(d0), 3), closer_m=round(closer, 3), other_sideways_m=round(keep, 3),
                    along_m=round(along0, 3))
        return (abs(d0) >= CLEAR_M and along0 >= -CAR_LEN / 2 and closer >= CUT_M and keep <= KEEP_M), nums

    def brake_test(self, s):
        """Car s braked hard (BRAKE_DECEL over BRAKE_WINDOW_S, the brake applied) where the reference plan goes
        BRAKE_SLACK faster than it now does (no corner calls for it)."""
        n = int(round(BRAKE_WINDOW_S / DT))
        h = self._window(s, n)
        if not h:
            return False
        decel = (h[0][2] - h[-1][2]) / BRAKE_WINDOW_S
        i = self.st[s]['idx']
        ahead = (i + np.arange(0, int(60.0 / self.tr.ds))) % self.tr.n
        v_plan = float(np.min(self.plan_v[ahead]))
        return decel >= BRAKE_DECEL and max(x[3] for x in h) > 0.2 and v_plan >= h[-1][2] + BRAKE_SLACK

    def blame(self, a, b):
        """The car at fault in a new contact of a and b (None: incidental), the rule and its numbers. In order:
        (0) the wrong way: one car went REVERSE_M or more backwards along the track over WINDOW_S, the other
        not (App. L IV 4);
        (1) rejoining: one car was past the track limits within REJOIN_S, the other not (FIA ISC App. L IV 2 d);
        (2) a cut-in: one moved sideways into the other, which kept its line (cut_in; FIA App. L IV 2 b, A2RL: the
        car ahead must leave room it had when the attempt began; the drone race's cut-in rule); (3) a brake test of
        the car ahead (brake_test); (4) the car behind, more than OVERLAP_M back (no overlap; A2RL: the leading car
        has the right of way); (5) alongside: the car that moved SQUEEZE_M more towards the other (squeeze), when the
        other car was within its view (in_view; 11-05: the cars see only ahead); (6) else incidental."""
        n = int(round(REJOIN_S / DT))
        off = [s for s in (a, b) if self.unit_k - self.st[s]['last_out_k'] <= n]
        g = self.gap(a, b)                           # > 0: b ahead
        nums = dict(gap_m=round(g, 2))
        k = int(round(WINDOW_S / DT))
        back_ = [s for s in (a, b) if (lambda h: h is not None and h[-1][0] < h[0][0] - REVERSE_M)(self._window(s, k))]
        if len(back_) == 1:
            return back_[0], 'wrong way', nums
        if len(off) == 1:
            return off[0], 'rejoining', nums
        ya, na = self.cut_in(a, b)
        yb, nb = self.cut_in(b, a)
        nums['cut_in'] = {a: na, b: nb}
        if ya != yb:
            return (a if ya else b), 'cut-in', nums
        front, back = (b, a) if g > 0 else (a, b)
        if abs(g) > OVERLAP_M:
            if self.brake_test(front):
                return front, 'brake test', nums
            return back, 'car behind', nums
        k = int(round(WINDOW_S / DT))
        ha, hb = self._window(a, k), self._window(b, k)
        if ha and hb:
            u = 1.0 if hb[0][1] >= ha[0][1] else -1.0
            ma, mb = (ha[-1][1] - ha[0][1]) * u, (hb[0][1] - hb[-1][1]) * u
            nums.update(moved_towards_m={a: round(ma, 3), b: round(mb, 3)})
            for sq, other, moved in ((a, b, ma - mb), (b, a, mb - ma)):
                if moved >= SQUEEZE_M:
                    seen = self.in_view(sq, other)
                    nums['other_in_view'] = seen
                    if seen:
                        return sq, 'squeeze', nums
        return None, 'incidental', nums

    # ------------------------------------------------------------------ blue flags, weaving
    def _blue_and_weave(self):
        ev, L, run = [], self.tr.length, self.running()
        green = self.t_green is not None
        for s in run:
            st = self.st[s]
            blue = False
            if green:
                for o in run:
                    if o == s:
                        continue
                    ahead = self.st[o]['prog'] - st['prog']        # race distance: o a lap or more ahead ...
                    behind = (st['prog'] - self.st[o]['prog']) % L   # ... and close behind s on the road
                    if ahead > L / 2 and 0.0 < behind < BLUE_M:
                        blue = True
            st['blue'] = blue
            st['blue_k'] = st['blue_k'] + 1 if blue else 0
            if st['blue_k'] * DT >= BLUE_S:
                st['blue_k'] = 0
                ev += self.penalise(s, PEN_S, 'ignoring blue flags', self.call('blue_flags_ignored', s))
            # weaving (FIA ISC App. L IV 2 b: one change of direction to defend a position): changes of direction of
            # the car's offset from the platform plan line on a straight (the centre line's curvature below
            # STRAIGHT_K; a corner, its turn-in included, resets the count), counted while it defends (a car within
            # DEFEND_M behind) and does not attack (no car within ATTACK_M ahead: pulling out to pass and back is no
            # defence)
            w = st['weave']
            dev = st['lat'] - float(self.plan_lat[st['idx']])
            others = [o for o in run if o != s]
            defended = green and any(0.0 < self.gap(o, s) < DEFEND_M for o in others)
            attacking = any(0.0 < self.gap(s, o) < ATTACK_M for o in others)
            if abs(float(self.tr.kappa[st['idx']])) > STRAIGHT_K or w['ext'] is None:
                w['dir'], w['ext'], w['turns'] = 0, dev, []
            elif w['dir'] == 0:
                if abs(dev - w['ext']) >= WEAVE_M:
                    w['dir'], w['ext'] = (1 if dev > w['ext'] else -1), dev
            elif (dev - w['ext']) * w['dir'] > 0:
                w['ext'] = dev
            elif (w['ext'] - dev) * w['dir'] >= WEAVE_M:
                w['dir'], w['ext'] = -w['dir'], dev
                if defended and not attacking:
                    w['turns'].append(self.unit_k)
            w['turns'] = [k for k in w['turns'] if (self.unit_k - k) * DT <= WEAVE_S]
            if defended and len(w['turns']) >= WEAVE_N:
                w['turns'] = []
                st['weaves'] += 1
                e = self.call('weaving', s, count=st['weaves'])
                if st['weaves'] == 1:
                    st['bw'] = True
                    ev += [e, self.call('black_white_flag', s, why='more than one change of direction')]
                else:
                    ev += self.penalise(s, PEN_S, 'weaving', e)
        return ev

    # ------------------------------------------------------------------ end
    def _end(self):
        t = self.t()
        run = self.running()
        why = None
        if not run:
            why = 'all cars finished or out'
        elif self.t_cheq is not None and t - self.t_cheq >= self.finish_grace():
            why = 'finish time limit'
        elif t >= self.time_limit():
            why = 'race time limit'
        if why is None:
            return []
        for s in run:
            self.st[s]['end_prog'] = self.st[s]['prog']
        res = dict(unit=1, kind='race', why=why, time_s=t, t_green_s=self.t_green, t_chequered_s=self.t_cheq,
                   classification=self.classification_rows(), calls=list(self.calls))
        self.results.append(res)
        self.done = True
        return [dict(type='unit_over', **{k: v for k, v in res.items() if k != 'calls'})]

    def finish_grace(self):
        return max(30.0, 1.2 * self.t_plan)

    def time_limit(self):
        return min(MAX_RACE_S, FORM_MAX_S + self.laps_total * 2.0 * self.t_plan)

    def ready(self):
        pass

    # ------------------------------------------------------------------ result
    def race_dist(self, s):
        st = self.st[s]
        p = st['end_prog'] if st['end_prog'] is not None else st['prog']
        return float(p - self.start_prog[s])

    def classification(self):
        """The seats in finishing order (see the module text)."""
        def key(s):
            st = self.st[s]
            laps = len(st['lap_times'])
            grp = {'finished': 0, 'running': 1, 'retired': 2, 'dsq': 3}[st['status']]
            if grp == 0:
                tail = (st['finish_t'] + self.penalty_s(s),)
            else:
                tail = (-self.race_dist(s),)
            return (grp, -laps, *tail, st['slot'])
        return sorted(self.field, key=key)

    def classified(self, s, cls=None):
        cls = cls or self.classification()
        st = self.st[s]
        win = len(self.st[cls[0]]['lap_times'])
        return st['status'] != 'dsq' and len(st['lap_times']) >= math.floor(CLASSIFIED_SHARE * win) and \
            len(st['lap_times']) > 0

    def points(self):
        cls = self.classification()
        out, place = {s: 0 for s in self.field}, 0
        for s in cls:
            if self.classified(s, cls):
                out[s] = self.points_table[place] if place < len(self.points_table) else 0
                place += 1
        return out

    def classification_rows(self):
        cls = self.classification()
        pts = self.points()
        rows = []
        for i, s in enumerate(cls, 1):
            st = self.st[s]
            rt = round(st['finish_t'] - self.t_green, 3) if st['finish_t'] is not None and self.t_green is not None else None
            rows.append(dict(place=i, car=s, number=C.SEAT_NUMBERS[s], grid=st['slot'], status=st['status'],
                             why=st['why'], laps=len(st['lap_times']), race_time_s=rt,
                             penalties_s=self.penalty_s(s), total_s=None if rt is None else round(rt + self.penalty_s(s), 3),
                             best_lap_s=min(st['lap_times']) if st['lap_times'] else None,
                             classified=self.classified(s, cls), points=pts[s], track_limits=st['limits'],
                             at_fault_contacts=st['at_fault'], distance_m=round(self.race_dist(s), 1),
                             lap_times_s=list(st['lap_times'])))
        return rows

    def scores(self):
        return self.points()

    def continuous(self):
        """{seat: the share of the winner's race in [0, 1]}: a finished car (its laps / the winner's) x (the winner's
        time / its time + penalties); any other car 0.9 x its distance / the winner's."""
        cls = self.classification()
        w = cls[0]
        sw = self.st[w]
        out = {}
        dw = max(self.race_dist(w), 1.0)
        tw = (sw['finish_t'] - self.t_green + self.penalty_s(w)) if sw['finish_t'] is not None and self.t_green else None
        for s in self.field:
            st = self.st[s]
            if st['status'] == 'dsq':
                out[s] = 0.0
            elif st['finish_t'] is not None and tw:
                share = len(st['lap_times']) / max(1, len(sw['lap_times']))
                out[s] = round(min(1.0, share * tw / (st['finish_t'] - self.t_green + self.penalty_s(s))), 6)
            else:
                out[s] = round(max(0.0, min(1.0, 0.9 * self.race_dist(s) / dw)), 6)
        return out

    # ------------------------------------------------------------------ timing (public)
    def tower(self):
        """The timing tower (public, as the broadcast's): the cars by laps and their last crossing of the timing line,
        with the gap to the leader at that line; updated only at the line."""
        rows = []
        for s in self.field:
            st = self.st[s]
            n = len(st['crossings'])
            rows.append((s, n, st['crossings'][-1] if n else None))
        lead = {}
        for s in self.field:
            for j, tc in enumerate(self.st[s]['crossings']):
                lead[j] = min(lead.get(j, tc), tc)
        grp = {'running': 0, 'finished': 0, 'retired': 1, 'dsq': 2}
        rows.sort(key=lambda r: (grp[self.st[r[0]]['status']], -r[1], r[2] if r[2] is not None else 0.0,
                                 self.st[r[0]]['slot']))
        out = []
        for i, (s, n, tc) in enumerate(rows, 1):
            st = self.st[s]
            out.append(dict(position=i, car=s, number=C.SEAT_NUMBERS[s], laps=len(st['lap_times']),
                            gap_s=round(tc - lead[n - 1], 3) if n else None,
                            last_lap_s=st['lap_times'][-1] if st['lap_times'] else None, status=st['status'],
                            penalties_s=self.penalty_s(s)))
        return out

    def yellow_sectors(self):
        """Race control's local yellow: YELLOW_BACK_M before a running car below SLOW_V on the road (information)."""
        out = []
        for s in self.running():
            st = self.st[s]
            if self.speed(s) < SLOW_V and abs(st['lat']) < WD.LIMIT_LAT and (self.t_green is not None):
                s_m = (st['prog'] % self.tr.length)
                out.append(dict(start_s_m=round((s_m - YELLOW_BACK_M) % self.tr.length, 1), length_m=YELLOW_BACK_M))
        return out

    # ------------------------------------------------------------------ state
    def digest(self):
        h = hashlib.sha256()
        h.update(np.asarray(self.data.qpos).tobytes()); h.update(np.asarray(self.data.qvel).tobytes())
        for s in self.seats:
            h.update(self.cars[s].state().tobytes())
        ref = dict(k=self.k, unit_k=self.unit_k, results=self.results, done=self.done, cmd=self.commands,
                   st={s: {k: v for k, v in self.st[s].items()} for s in self.seats}, calls=self.calls,
                   flag=self.flag, green=self.t_green, cheq=self.t_cheq)
        h.update(json.dumps(ref, sort_keys=True, default=float).encode())
        return h.hexdigest()

    def render_state(self):
        mp, mq = [], []
        for s in self.seats:
            p, q = self.cars[s].wheel_poses()
            mp += p.tolist(); mq += q.tolist()
        return {'qpos': np.asarray(self.data.qpos).tolist(), 'mocap_pos': mp, 'mocap_quat': mq}


# ---------------------------------------------------------------------------------------------------- batched physics
def apply_cars(cars, dt):
    """Car.apply for several cars of one model at once (the same model and numbers, the arrays stacked over the cars:
    one set of numpy operations per substep instead of one per car). Element by element it computes what Car.apply
    computes; tests/test_race.py checks it against Car.apply."""
    if not cars:
        return
    c0 = cars[0]
    m, d, p = c0.m, c0.d, c0.p
    n = len(cars)
    for c in cars:                                   # actuators (scalar per car)
        cm = c.cmd
        c.delta += float(np.clip(cm['steer'] - c.delta, -p['steer_rate'] * dt, p['steer_rate'] * dt))
        c.brake += (cm['brake'] - c.brake) * (1 - math.exp(-dt / p['brake_tau']))
        if cm['gear'] != c.gear and c.shift_left <= 0:
            g_new = c.gear + int(np.sign(cm['gear'] - c.gear))
            w_r = c.omega[2:].mean()
            if w_r * p['gears'][g_new - 1] * 60 / (2 * math.pi) < p['rpm_max'] * 1.02:
                c.gear = g_new; c.shift_left = p['shift_time']
    bids = [c.bid for c in cars]
    R = np.asarray(d.xmat[bids]).reshape(n, 3, 3)
    x = np.asarray(d.xpos[bids])
    va = np.array([c.vadr for c in cars])
    qv = np.asarray(d.qvel)
    v = np.stack([qv[a:a + 3] for a in va])
    w = np.einsum('nij,nj->ni', R, np.stack([qv[a + 3:a + 6] for a in va]))
    up = R[:, :, 2]
    hp = c0.hp
    hp_w = x[:, None, :] + np.einsum('wj,nij->nwi', hp, R)
    dist = np.full((n, 4), np.inf)
    gid = c0._gid
    for i, c in enumerate(cars):
        for k in range(4):
            dd = mujoco.mj_ray(m, d, hp_w[i, k], -up[i], c.raygroup, 1, -1, gid)
            if dd >= 0: dist[i, k] = dd
    nrm = np.array([0.0, 0.0, 1.0])
    comp = c0.L0[None, :] - (dist - p['r_wheel'])
    comp = np.where(np.isfinite(comp), comp, -1.0)
    on = comp > 0
    pc = hp_w - np.minimum(dist, 5.0)[:, :, None] * up[:, None, :]
    vp = v[:, None, :] + C._cross(w[:, None, :], pc - x[:, None, :])
    vn = vp @ nrm
    Fz = np.where(on, p['k_wheel'] * comp - p['c_wheel'] * vn, 0.0)
    Fz = np.maximum(Fz, 0.0); on &= Fz > 0
    delta = np.array([c.delta for c in cars])
    cs, sn = np.cos(delta), np.sin(delta)
    fwd_b = R[:, :, 0]
    fwd_f = cs[:, None] * R[:, :, 0] + sn[:, None] * R[:, :, 1]
    fw = np.stack([fwd_f, fwd_f, fwd_b, fwd_b], axis=1)
    xt = fw - (fw @ nrm)[:, :, None] * nrm[None, None, :]; xt /= np.linalg.norm(xt, axis=2)[:, :, None]
    yt = C._cross(np.broadcast_to(nrm, xt.shape), xt)
    vx = np.einsum('nwi,nwi->nw', vp, xt); vy = np.einsum('nwi,nwi->nw', vp, yt)
    r = p['r_wheel']
    omega = np.stack([c.omega for c in cars])
    xd = np.stack([c.xd for c in cars]); yd = np.stack([c.yd for c in cars])
    vsx = vx - omega * r
    for st, vs, sig in ((xd, vsx, p['sigma_x']), (yd, vy, p['sigma_y'])):
        a = np.abs(vx) / sig; e = np.exp(-a * dt)
        st[:] = np.where(a > 1e-6, st * e + vs * (1 - e) / np.maximum(a, 1e-6), st + vs * dt)
    xd[:] = np.clip(xd, -p['sigma_x'], p['sigma_x'])
    yd[:] = np.clip(yd, -1.732 * p['sigma_y'], 1.732 * p['sigma_y'])
    xd[~on] *= 0.5; yd[~on] *= 0.5
    kap = xd / p['sigma_x']; alp = np.arctan(yd / p['sigma_y'])
    rho = np.hypot(kap, alp)
    mu_ax, B_ax = c0.mu_ax[None, :], c0.B_ax[None, :]
    mu = mu_ax * np.clip(1 - p['load_sens'] * (Fz / p['Fz0'] - 1), 0.5, 1.2)
    F = C.mf(rho, B_ax, p['C'], mu, p['E']) * Fz
    ux = np.where(rho > 1e-9, kap / np.maximum(rho, 1e-9), 0.0); uy = np.where(rho > 1e-9, alp / np.maximum(rho, 1e-9), 0.0)
    fx = -F * ux; fy = -F * uy
    fade = np.clip(1 - np.abs(vx) / 1.0, 0, 1)
    cdmp = 2 * 0.6 * np.sqrt(np.maximum(B_ax * p['C'] * mu * Fz, 0) / p['sigma_y'] * p['mass'] / 4)
    fx -= fade * cdmp * vsx / max(1.0, 1.0); fy -= fade * cdmp * vy
    lim = mu * Fz; mag = np.hypot(fx, fy); sc = np.where(mag > lim, lim / np.maximum(mag, 1e-12), 1.0)
    fx *= sc; fy *= sc
    fx -= p['c_rr'] * Fz * np.tanh(vx / 0.5)
    fx[~on] = 0.0; fy[~on] = 0.0
    Fw = fx[:, :, None] * xt + fy[:, :, None] * yt + Fz[:, :, None] * nrm
    force = Fw.sum(axis=1)
    torque = C._cross(pc - x[:, None, :], Fw).sum(axis=1)
    u = np.einsum('ni,ni->n', v, R[:, :, 0])
    drag_s = np.array([c.drag_scale for c in cars]); down_s = np.array([c.down_scale for c in cars])
    down = 0.5 * C.RHO * p['ClA'] * down_s * u * u
    pf, pr = x + R[:, :, 0] * p['lf'], x - R[:, :, 0] * p['lr']
    Df, Dr = -up * (down * p['aero_front'])[:, None], -up * (down * (1 - p['aero_front']))[:, None]
    force += Df + Dr; torque += C._cross(pf - x, Df) + C._cross(pr - x, Dr)
    force += -0.5 * C.RHO * p['CdA'] * drag_s[:, None] * np.linalg.norm(v, axis=1)[:, None] * v
    d.xfrc_applied[bids, :3] = force; d.xfrc_applied[bids, 3:] = torque
    Tb_share = np.array([p['brake_bias'] / 2] * 2 + [(1 - p['brake_bias']) / 2] * 2)
    for i, c in enumerate(cars):                     # drivetrain and wheel spin (scalar per car)
        ratio = p['gears'][c.gear - 1]
        w_r = omega[i, 2:].mean()
        w_e = max(p['rpm_idle'] * 2 * math.pi / 60, w_r * ratio)
        c.rpm = w_e * 60 / (2 * math.pi)
        T_avail = min(p['T_max'], p['P_max'] / w_e) if c.rpm < p['rpm_max'] else 0.0
        thr = c.cmd['throttle']
        if c.shift_left > 0:
            c.shift_left -= dt; T_e = 0.0
        else:
            T_e = thr * T_avail - (1 - thr) * p['T_engine_brake'] * (w_r > 1.0)
        T_wheel = np.array([0.0, 0.0, 0.5, 0.5]) * T_e * ratio * (p['eta'] if T_e > 0 else 1.0)
        om = omega[i] + dt * (T_wheel - r * fx[i]) / p['I_wheel']
        dw = c.brake * p['T_brake_max'] * Tb_share * dt / p['I_wheel']
        c.omega = np.sign(om) * np.maximum(np.abs(om) - dw, 0.0)
        c.angle = np.mod(c.angle + c.omega * dt, 2 * math.pi)
        c.xd, c.yd = xd[i].copy(), yd[i].copy()
        c.Fz, c.fx, c.fy, c.kappa, c.alpha, c.dist = Fz[i], fx[i], fy[i], kap[i], alp[i], dist[i]
