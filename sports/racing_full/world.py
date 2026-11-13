"""racing_full world: the MuJoCo scene, the cars, the scripted defender and the referee (formats time_trial, passing).

time_trial  seat A alone. RUNS runs; a run starts at rest START_BACK m before the timing line and lasts two timed laps
            (the first from the near-standing crossing, the second flying). A lap counts (is valid) unless the car
            exceeded track limits (all four wheels past a white line) or the yellow-flag speed limit during it. Run 2
            has a double-yellow sector (seeded, YELLOW_LEN m before a corner, YELLOW_KMH). Touching the barrier ends
            the run (DNF). A lap counts only when the car passes its furthest progress over the timing line (driving
            back over the line and across it again gains no lap), and a car WRONG_WAY_M behind its own furthest
            progress drives the wrong way: the run ends (DNF), as format race retires it (grandprix.WRONG_WAY_M). The
            run ends after its second lap, at a DNF or at its time limit.
passing     seat A (attacker) against the scripted defender (side "opponent"), after the Indy Autonomous Challenge
            passing competition: the defender starts DEF_AHEAD m ahead and drives the published defender line (the
            minimum-curvature line) at a constant fraction PACE[level] of the reference speed plan, never blocks, and
            keeps its distance to a car ahead in its lane. A pass is complete when the attacker leads by PASS_LEAD m
            along the track, on track and without a track-limit call in the last PASS_CLEAN_S s. The attempt is lost
            at an at-fault contact, the barrier, MAX_LIMITS track-limit calls, or when the defender has driven DEF_LAPS laps.
            ATTEMPTS attempts; the first complete pass wins the match.
Contacts: a car-car contact is judged by the leading car's right of way (A2RL): the car behind is at fault; with the
cars alongside (less than ALONGSIDE_M apart along the track) the attacker is (the defender holds its published line,
IAC). Slipstream: a car within DRAFT_MAX m behind another and less than DRAFT_LAT m to its side loses up to DRAFT_DRAG of
its drag and DRAFT_DOWN of its downforce (est.).
"""
from __future__ import annotations

import hashlib
import json
import math

import mujoco
import numpy as np

import car as C
import driver as D
import track as T

DT, PHYSICS_DT = 0.01, 0.002
NSUB = int(round(DT / PHYSICS_DT))
CAM_W, CAM_H, CAM_FOVY = 480, 270, 60
RUNS, ATTEMPTS = 2, 2
START_BACK, DEF_AHEAD = 15.0, 25.0
DEF_LAPS = 2                                   # an attempt lasts until the defender has driven two laps (IAC 2022: two laps)
PACE = {1: 0.80, 2: 0.94, 3: 0.96}            # racing-full-5.3 (the user's unified level rule, 11-06: exactly three
                                               # official levels, the hardest kept): racing-full-5.2's levels 1, 3, 4
                                               # renumbered 1, 2, 3; its level 2 (0.88) is gone: no attacker told it from
                                               # level 1 (truth reference 64 % at both, the narrow play 70 % at both, 40
                                               # seeds each, LEVELS-C 11-06; sport.toml revision note).
                                               # racing-full-3: level 4 (now 3) 0.98 -> 0.97 (no privileged program won 0.98;
                                               # narrow_truth wins some seeds at 0.97, the internal screening notes 6.7).
                                               # racing-full-4: 0.97 -> 0.96 by the same rule: at x1 (program latency 2,
                                               # the defender a seat 2 steps late) narrow_truth wins 0/20 at 0.97, 2/10 at
                                               # 0.96, 6/10 at 0.95 (0.94, now level 2: 7/10); internal release notes
REF_F = 0.95                                   # the reference plan's grip fraction (lap time of the score)
PASS_LEAD, PASS_CLEAN_S, MAX_LIMITS = 30.0, 3.0, 3
ALONGSIDE_M = 4.0
HALF_W = 0.955                                 # car half width (1.91 m)
LIMIT_LAT = T.WIDTH / 2 + HALF_W               # all four wheels past the white line
BARRIER_LAT = T.BARRIER - HALF_W               # the car's side touches the barrier
LIMIT_REARM_S = 1.0
CAP_LAPS = 5.0                                 # racing-full-3.2 (10-31: a failed attempt counts at the event's time cap):
                                               # the time trial's lap time cap is CAP_LAPS x the reference lap; a match without a
                                               # valid lap counts as a lap at the cap, score 1 / CAP_LAPS = 0.2 (before: 0.25 x
                                               # the share of two laps covered). Every lap a run allows is faster than the cap
                                               # (a run ends by min(MAX_RUN_S, 3.6 t_plan + 30) < 5 t_plan for any plan lap above
                                               # 21.4 s; the circuits' are 45-55 s), so a failure is the worst score and the mean
                                               # of attempts stays in [0.2, 1.5] (0 only for a forfeit)
FAIL_SCORE = 1.0 / CAP_LAPS
STOP_S = 10.0                                  # a car below 1 m/s for this long ends its run / attempt (stopped)
MAX_RUN_S, MAX_ATTEMPT_S = 250.0, 380.0         # racing-full-3: hard caps of a run / an attempt (sport.toml [termination]);
                                               # above the rule limits 3.6 t_plan + 30 s and 5 t_plan / PACE[1] for any
                                               # plan lap up to 60 s (200 circuits: t_plan 45.6-54.4 s), so they never bind
YELLOW_LEN, YELLOW_KMH = 250.0, 100.0
WRONG_WAY_M = 30.0                             # racing-full-5.2 (the review of 11-05, item 1): a car this far behind its own
                                               # furthest progress drives the wrong way: DNF (FIA ISC App. L IV 4: driving
                                               # against the race direction is forbidden); format race uses the same constant
DRAFT_MAX, DRAFT_MIN, DRAFT_LAT, DRAFT_DRAG, DRAFT_DOWN = 60.0, 5.0, 2.5, 0.30, 0.15
FAULTS = ('barrier', 'wrong way', 'contact: the attacker at fault', f'{MAX_LIMITS} track-limit calls')
SEATS = ('A', 'B')                             # B = the scripted defender (side "opponent") in passing
COLORS = {'A': '.85 .12 .10 1', 'B': '.10 .35 .85 1',
          # racing-full-5, format race (grandprix.py): the four more cars of the six-car field
          'C': '.10 .70 .22 1', 'D': '.95 .80 .08 1', 'E': '.78 .12 .78 1', 'F': '.98 .48 .04 1',
          # racing-full-5.6, format race7: the seventh car (teal: hue 178 degrees, 42 or more from every other paint, the
          # kerbs' red and the barrier's blue, so a camera tells it apart as it tells the six apart)
          'G': '.05 .68 .66 1'}
EXTRA_TEX = ('G',)                             # race7's seventh car's decals: only a scene with car G loads them


# ---------------------------------------------------------------------------------------------------- scene
def scene_assets(seats=()):
    """The files the formula look references (MjModel / renderers.base.Scene assets: name -> bytes). The decals of an
    EXTRA_TEX car (race7's G) only when `seats` has it: every other scene gets the same files as before race7."""
    return {p.name: p.read_bytes() for p in sorted((C.ASSETS / 'tex').glob('*.png'))
            if p.stem.rsplit('_', 1)[-1] not in EXTRA_TEX or p.stem.rsplit('_', 1)[-1] in seats}


def _strip(xy_a, xy_b, z):
    n = len(xy_a)
    V = np.zeros((2 * n, 3)); V[0::2, :2] = xy_a; V[1::2, :2] = xy_b; V[:, 2] = z
    i = np.arange(n); a, b, c, d = 2 * i, 2 * i + 1, (2 * i + 2) % (2 * n), (2 * i + 3) % (2 * n)
    return V, np.r_[np.c_[a, b, d], np.c_[a, d, c]]


def _blocks(A, B, z0, z1, phase, every=2, wall=False):
    """Alternating blocks along two polylines: flat quads (kerbs) or vertical walls from A at z0..z1 (barrier)."""
    V, F = [], []
    n = len(A)
    for i in range(phase, n, every):
        j = (i + every // 2) % n
        k = len(V)
        if wall:
            V += [[*A[i], z0], [*A[j], z0], [*A[j], z1], [*A[i], z1]]
        else:
            V += [[*A[i], z0], [*B[i], z0], [*B[j], z0], [*A[j], z0]]
        F += [(k, k + 1, k + 2), (k, k + 2, k + 3), (k, k + 2, k + 1), (k, k + 3, k + 2)]    # both faces
    return np.array(V, float), np.array(F)


def _fmt(a, f='{:.3f}'):
    return ' '.join(f.format(x) for x in np.asarray(a).ravel())


def scene_xml(seed, seats=('A',), look='formula', poses=None, lod=False):
    """The MJCF scene of a circuit with `seats` cars on the grid. Physics: the ground plane (geom group 1, the
    wheels' rays) and the car boxes; every road marking, kerb, barrier and mast is a visual mesh. look 'physics'
    (the simulation): no visuals, no cameras; the bodies and joints are the same in both looks. poses: {seat: (xy,
    yaw)} instead of grid_pose (format race: grandprix.grid_poses). lod (format race, racing-full-5.1): the cars'
    far look for the players' camera (car.LOD_*; sport.toml [observation.camera_lod] far_lod)."""
    tr = T.circuit(seed)
    W, K = T.WIDTH, T.KERB
    assets, geoms = [], []
    if look == 'formula':
        meshes = {
            'road': (_strip(tr.edges(W / 2), tr.edges(-W / 2), 0.01), '.13 .13 .14 1'),
            'line_l': (_strip(tr.edges(W / 2), tr.edges(W / 2 - 0.25), 0.015), '.9 .9 .9 1'),
            'line_r': (_strip(tr.edges(-W / 2 + 0.25), tr.edges(-W / 2), 0.015), '.9 .9 .9 1'),
            'runoff': (_strip(tr.edges(T.BARRIER), tr.edges(-T.BARRIER), 0.004), '.17 .21 .27 1'),
        }
        for side, (a, b) in (('l', (W / 2, W / 2 + K)), ('r', (-W / 2 - K, -W / 2))):
            for ph, col in ((0, '.75 .08 .07 1'), (2, '.9 .9 .9 1')):
                meshes[f'kerb_{side}{ph}'] = (_blocks(tr.edges(a), tr.edges(b), 0.012, 0, ph, every=4), col)
            E = tr.edges(T.BARRIER if side == 'l' else -T.BARRIER)
            for ph, col in ((0, '.15 .30 .75 1'), (4, '.85 .85 .88 1')):
                meshes[f'wall_{side}{ph}'] = (_blocks(E, E, 0.0, 1.1, ph, every=8, wall=True), col)
        p0, n0, t0 = tr.xy[0], tr.normal[0], tr.tangent[0]
        sf = np.array([[*(p0 + n0 * W / 2), .016], [*(p0 - n0 * W / 2), .016], [*(p0 - n0 * W / 2 + t0), .016],
                       [*(p0 + n0 * W / 2 + t0), .016]])
        meshes['sfline'] = ((sf, np.array([(0, 1, 2), (0, 2, 3)])), '.95 .95 .95 1')
        masts, lamps = [], []
        for i in range(0, tr.n, 75):                           # floodlight masts outside the barrier
            for s in (1, -1):
                p = tr.xy[i] + tr.normal[i] * s * (T.BARRIER + 5)
                masts.append(p); lamps.append(p)
        for name, (VF, col) in meshes.items():
            V, F = VF
            assets.append(f'<mesh name="{name}" inertia="shell" vertex="{_fmt(V)}" face="{_fmt(F, "{:d}")}"/>')
            geoms.append(f'<geom type="mesh" mesh="{name}" contype="0" conaffinity="0" rgba="{col}"/>')
        for p in masts:
            geoms.append(f'<geom type="box" pos="{p[0]:.2f} {p[1]:.2f} 9" size=".25 .25 9" contype="0" conaffinity="0" rgba=".35 .35 .38 1"/>'
                         f'<geom type="box" pos="{p[0]:.2f} {p[1]:.2f} 18.3" size="1.4 .5 .4" contype="0" conaffinity="0" material="lamp"/>')
        assets.append('<material name="lamp" emission="1" rgba="1 .97 .85 1"/>' + C.formula().assets_xml(seats, lod=lod))
    cars = []
    for k, seat in enumerate(seats):
        pos, yaw = poses[seat] if poses else grid_pose(tr, seat if len(seats) > 1 else 'A')
        cars.append(C.car_xml(f'car_{seat}', pos=(pos[0], pos[1], 0.0), yaw=yaw, color=COLORS[seat], look=look, seat=seat,
                              lod=lod and look == 'formula'))
    lights = ('<light directional="true" pos="0 0 100" dir=".2 .3 -1" diffuse=".55 .55 .52" specular=".2 .2 .2" castshadow="false"/>'
              if look == 'formula' else '')
    return (f'<mujoco model="racing_full"><compiler angle="radian"/>'
            f'<option timestep="{PHYSICS_DT}" integrator="implicitfast"/><size memory="32M"/>'
            f'<visual><global offwidth="1280" offheight="720"/><map znear="0.002" zfar="60"/><quality shadowsize="0"/>'
            f'<headlight ambient=".25 .25 .27" diffuse=".35 .35 .35" specular=".1 .1 .1"/></visual>'
            f'<statistic extent="100" center="0 0 0"/><asset>{"".join(assets)}</asset><worldbody>{lights}'
            f'<geom name="ground" type="plane" size="3000 3000 1" group="1" rgba=".07 .09 .07 1" contype="1" conaffinity="2"/>'
            f'{"".join(geoms)}{"".join(cars)}</worldbody></mujoco>')


def grid_pose(tr, seat):
    """Start pose: A START_BACK m before the line on the centre line; B (passing) DEF_AHEAD m ahead of A, on the
    defender line."""
    if seat == 'A':
        s = -START_BACK
        i = int(round(s / tr.ds)) % tr.n
        p = tr.xy[i] + tr.tangent[i] * (s - (i * tr.ds - tr.length))
        return p, float(tr.psi[i] if i else tr.psi[0])
    rl = tr.raceline()
    j = int(round((DEF_AHEAD - START_BACK) / rl.ds)) % len(rl.s)
    return rl.xy[j], float(rl.psi[j])


# ---------------------------------------------------------------------------------------------------- the defender
class Defender:
    """The scripted defender's program (passing; level 1-3 = PACE[level] of the reference speed plan). racing-full-4:
    it runs as a platform seat (plugin.RacingFull.platform_program, a process of its own with a player seat's CPUs;
    core/platform_seat.py), fed World.defender_view() of every step in order; the same class decides inside the world
    when there is no platform seat. Stateful (the tracker's index, its traction control and ABS); a new unit (run or
    attempt) starts it afresh. The levels differ only in this decision: the share of the reference pace it drives
    at; the car, its physics and its view are the same at every level."""

    def __init__(self, tr, level):
        rl = tr.raceline()
        v, a, _ = D.speed_profile(rl, C.PARAMS, f_lat=REF_F, f_brake=REF_F)
        f = PACE.get(int(level), 1.0)
        self.rl, self.v, self.a = rl, v * f, a * f ** 2
        self.unit = None
        self.drv = None

    def reset(self):
        self.drv = D.RefDriver(self.rl, self.v, self.a)

    def decide(self, view, unit=None):
        """view = World.defender_view(k) -> a drive command {throttle, brake, steer, gear}: its racing line at its
        pace, braking to keep its distance to a car ahead in its lane (your car, seen view_lag steps late)."""
        if self.drv is None or unit != self.unit:
            self.unit = unit
            self.reset()
        cmd = self.drv.act(view['x'], view['y'], view['yaw'], view['v'], view['rpm'], view['gear'], view['wheel_v'],
                           view['yaw_rate'])
        att = view.get('att')
        if att is not None:                            # keep its distance to a car ahead in its lane (never blocks)
            gap = att['prog_m'] - view['prog_m']
            if 0 < gap < 45 and abs(att['lat_m'] - view['lat_m']) < 3.0:
                v_keep = max(0.0, att['v_m_s'] + 0.5 * (gap - 18.0))
                if view['v'] > v_keep:
                    cmd = dict(cmd, throttle=0.0, brake=min(1.0, 0.25 * (view['v'] - v_keep)))
        return {k: (int(cmd[k]) if k == 'gear' else float(cmd[k])) for k in ('throttle', 'brake', 'steer', 'gear')}


# ---------------------------------------------------------------------------------------------------- world
class World:
    def __init__(self, seed=1, fmt='time_trial', level=1, seat_mode=False, view_lag=0, field=None):
        self.seed, self.fmt, self.level = int(seed), fmt, int(level)
        self.passing = fmt == 'passing'
        # B13 (11-04): field = the cars on the course of a practice world (plugin.practice_config): ('A',) your car
        # alone (opponent none: a passing world without its defender), ('A', 'B') with car B (#23) driven by the practice
        # player or by you (seat_mode: its commands come through set_command('B', ...)), in either format; a match has
        # its format's cars (time_trial A; passing A and the defender B)
        self.seats = tuple(field) if field else (SEATS if self.passing else ('A',))
        self.two = 'B' in self.seats
        self.tr = T.circuit(self.seed)
        self.model = mujoco.MjModel.from_xml_string(scene_xml(self.seed, self.seats, look='physics'))
        self.data = mujoco.MjData(self.model)
        self.cars = {s: C.Car(self.model, self.data, f'car_{s}') for s in self.seats}
        self.box = {s: self.model.geom(f'car_{s}_box').id for s in self.seats}
        rl = self.tr.raceline()
        v, a, _ = D.speed_profile(rl, C.PARAMS, f_lat=REF_F, f_brake=REF_F)
        self.t_plan = float(np.sum(rl.ds / v))                    # the reference plan's lap time
        self.def_v, self.def_a = v * PACE.get(self.level, 1.0), a * PACE.get(self.level, 1.0) ** 2
        corners = self.tr.corners()
        rng = np.random.Generator(np.random.PCG64([self.seed, 0x7E11]))
        c = corners[int(rng.integers(1, len(corners)))]
        self.yellow = ((c[1] - YELLOW_LEN) % self.tr.length, YELLOW_LEN)    # (start s, length) in run 2
        self.max_units = ATTEMPTS if self.passing else RUNS
        self.results, self.k, self.unit_k = [], 0, 0
        self.done, self.awaiting_review = False, False
        self.commands = {'A': dict(throttle=0.0, brake=1.0, steer=0.0, gear=1)}
        # racing-full-4 (core 0.5.6, framework v0.1 rule 1.4): the defender as a platform seat. seat_mode: its program
        # (Defender, in a process of its own) decides from defender_view() and its commands come back through the
        # core's act path (set_command('B', ...)); step() decides nothing for it. Without it (an old episode, a
        # screening run) the defender is decided inside the step from the same view, as before
        self.seat_mode = bool(seat_mode) and self.two
        self.view_lag = max(0, int(view_lag))          # the steps the defender sees your car late (the camera's L)
        self.start_unit()

    # ------------------------------------------------------------------ units
    def start_unit(self):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        for s, c in self.cars.items():
            p, yaw = grid_pose(self.tr, s)
            d.qpos[c.qadr:c.qadr + 7] = [p[0], p[1], c.p['h_cg'], math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            c.reset(); c.command(0.0, 1.0, 0.0, 1)
        mujoco.mj_forward(m, d)
        self.unit_k = 0
        self.commands['A'] = dict(throttle=0.0, brake=1.0, steer=0.0, gear=1)
        if self.two:
            self.commands['B'] = dict(throttle=0.0, brake=1.0, steer=0.0, gear=1)
        self.defender = (Defender(self.tr, self.level) if self.two and not self.seat_mode else None)
        self.att_ring = {}                             # k -> your car as the defender sees it (view_lag steps late)
        self.def_queue = []
        if getattr(self, 'platform_link', None) is not None:
            self.platform_link.clear('unit_over')
        self.st = {s: dict(idx=0, prog=None, best=None, laps=0, lap_start=None, lap_valid=True, limits=0,
                           limit_out=False, limit_in_k=0, last_limit_k=-10 ** 9, yellow_viol=False, dnf=False,
                           dnf_why=None, lap_times=[], slow_k=0)
                   for s in self.seats}
        for s in self.seats:
            self.st[s]['prog'] = self.st[s]['best'] = self._project(s)
        self.contact_prev = False
        self.unit_events, self.calls = [], []
        self.min_gap = DEF_AHEAD
        self.pass_k = None
        self.flag = 'green'

    def _project(self, s):
        st = self.st[s]
        p = self.data.xpos[self.cars[s].bid]
        i, along, lat = self.tr.project(p, st['idx'] if st['prog'] is not None else None)
        prev = st['prog']
        st['idx'], st['lat'] = i, lat
        if prev is None:
            return along - (self.tr.length if along > self.tr.length / 2 else 0.0)
        base = prev - (prev % self.tr.length)
        cand = base + along
        for c in (cand - self.tr.length, cand, cand + self.tr.length):
            if abs(c - prev) < self.tr.length / 2:
                return c
        return cand

    @property
    def unit(self):
        return len(self.results)

    def in_yellow(self, prog):
        if self.passing or self.unit != 1:
            return False
        s0, L = self.yellow
        return (prog - s0) % self.tr.length < L

    # ------------------------------------------------------------------ step
    def set_command(self, cmd, seat='A'):
        self.commands[seat] = dict(cmd)

    def defender_view(self, k):
        """What the defender's program sees at step k: its own car's true state now (as your GNSS/INS fix, without
        noise) and your car's place on the track view_lag steps before (as a camera would show it, L late; declared
        RFP1): plain data. Called once per step (after step k-1 = the state step k starts from)."""
        d, B = self.data, self.cars['B']
        A = self.cars['A']
        R = d.xmat[B.bid].reshape(3, 3)
        self.att_ring[int(k)] = (float(self.st['A']['prog']), float(self.st['A']['lat']),
                                 float(np.linalg.norm(d.qvel[A.vadr:A.vadr + 2])))
        for old in [x for x in self.att_ring if x < k - self.view_lag - 4]:
            del self.att_ring[old]
        k_seen = max([x for x in self.att_ring if x <= k - self.view_lag] or [None], key=lambda x: -1 if x is None else x)
        att = None
        if k_seen is not None:
            pa, la, va = self.att_ring[k_seen]
            att = dict(k=k_seen, prog_m=pa, lat_m=la, v_m_s=va)
        return dict(k=int(k), x=float(d.xpos[B.bid, 0]), y=float(d.xpos[B.bid, 1]), yaw=math.atan2(R[1, 0], R[0, 0]),
                    v=float(np.linalg.norm(d.qvel[B.vadr:B.vadr + 2])), rpm=float(B.rpm), gear=int(B.gear),
                    wheel_v=[float(x) for x in B.omega * B.p['r_wheel']], yaw_rate=float(d.qvel[B.vadr + 5]),
                    prog_m=float(self.st['B']['prog']), lat_m=float(self.st['B']['lat']), att=att)

    def step(self):
        """One 10 ms control step; returns the referee events of the step."""
        if self.done or self.awaiting_review:
            return []
        d = self.data
        ev = []
        A = self.cars['A']
        if self.st['A']['dnf']:
            A.command(0.0, 1.0, 0.0, A.gear)
        else:
            c = self.commands['A']; A.command(c['throttle'], c['brake'], c['steer'], c['gear'])
        if self.two:
            B = self.cars['B']
            if self.defender is not None:              # inside the world (no platform seat): the same program, same view
                link = getattr(self, 'platform_link', None)   # core 0.4.7 (core/parity.py): the seat's act timing
                cmd = self.defender.decide(self.defender_view(self.k), self.unit)
                if link is None:
                    self.def_queue.append(cmd)
                    if len(self.def_queue) > 1:
                        self.commands['B'] = self.def_queue.pop(0)
                else:                                  # decided now, in effect at k + L (L = 0), as the attacker's
                    link.submit(self.k, [cmd], {'truth': self.k - self.view_lag})
                    for q in link.due(self.k):
                        self.commands['B'] = dict(q)
            q = self.commands['B']; B.command(q['throttle'], q['brake'], q['steer'], q['gear'])
            self._slipstream()
        for _ in range(NSUB):
            for c in self.cars.values():
                c.apply(PHYSICS_DT)
            mujoco.mj_step(self.model, d)
        self.k += 1; self.unit_k += 1
        t = round(self.unit_k * DT, 2)
        for s in self.seats:
            ev += self._referee_car(s, t)
        if self.two:
            ev += self._referee_pair(t)
        ev += self._unit_end(t)
        return ev

    def _slipstream(self):
        for s in self.seats:
            o = 'B' if s == 'A' else 'A'
            gap = self.st[o]['prog'] - self.st[s]['prog']
            f = 0.0
            if DRAFT_MIN < gap < DRAFT_MAX and abs(self.st[o]['lat'] - self.st[s]['lat']) < DRAFT_LAT:
                f = 1.0 - (gap - DRAFT_MIN) / (DRAFT_MAX - DRAFT_MIN)
            c = self.cars[s]
            c.drag_scale, c.down_scale = 1.0 - DRAFT_DRAG * f, 1.0 - DRAFT_DOWN * f

    def _referee_car(self, s, t):
        st, ev = self.st[s], []
        if st['dnf']:
            return ev
        st['prog'] = prog = self._project(s)
        lat = st['lat']
        L = self.tr.length
        v = float(np.linalg.norm(self.data.qvel[self.cars[s].vadr:self.cars[s].vadr + 2]))
        # the timing line (s = 0, k L): laps. racing-full-5.2 (the review of 11-05, item 1): a lap counts only when the car
        # passes its furthest progress over the line, as format race (grandprix.py): crossing the line, turning back
        # over it and crossing it again gains no lap (it counted before: a 16.78 s 'lap', score 1.5)
        best = st['best']
        new_lap = math.floor(prog / L) > math.floor(best / L) and prog > 0
        if new_lap:
            if st['lap_start'] is not None:
                lt = round(t - st['lap_start'], 3)
                st['lap_times'].append(dict(time_s=lt, valid=st['lap_valid'] and not st['yellow_viol']))
                st['laps'] += 1
                ev.append(dict(type='lap', car=s, lap=st['laps'], time_s=lt, valid=st['lap_times'][-1]['valid']))
            st['lap_start'], st['lap_valid'], st['yellow_viol'] = t, True, False
        st['best'] = max(best, prog)
        if st['best'] - prog > WRONG_WAY_M:            # the wrong way: the run / attempt ends (DNF)
            st['dnf'], st['dnf_why'] = True, 'wrong way'
            ev.append(dict(type='wrong_way', car=s, t=t, behind_m=round(st['best'] - prog, 1)))
            if s == 'A': self.calls.append(ev[-1])
            return ev
        # track limits: a call when all four wheels go past a white line (after LIMIT_REARM_S back inside), and again
        # when the car is still past it as it crosses the timing line (the new lap's call). racing-full-5.2 (the review
        # of 11-05, item 2): a lap with the car past the line at any step is deleted; before, only the call deleted it, so a
        # car that stayed outside over the timing line kept its next lap valid
        out = abs(lat) > LIMIT_LAT
        if out and ((not st['limit_out'] and self.unit_k - st['limit_in_k'] >= LIMIT_REARM_S / DT)
                    or (st['limit_out'] and new_lap)):
            st['limits'] += 1; st['last_limit_k'] = self.unit_k
            ev.append(dict(type='track_limits', car=s, t=t, count=st['limits']))
            if s == 'A': self.calls.append(ev[-1])
        if out:
            st['lap_valid'] = False
        if not out and st['limit_out']:
            st['limit_in_k'] = self.unit_k
        st['limit_out'] = out
        # the yellow sector's speed limit
        if s == 'A' and self.in_yellow(prog) and v > YELLOW_KMH / 3.6 + 0.5 and not st['yellow_viol']:
            st['yellow_viol'] = True
            ev.append(dict(type='yellow_violation', car=s, t=t, speed_kmh=round(v * 3.6, 1)))
            self.calls.append(ev[-1])
        st['slow_k'] = st['slow_k'] + 1 if v < 1.0 else 0
        # the barrier
        if abs(lat) > BARRIER_LAT:
            st['dnf'], st['dnf_why'] = True, 'barrier'
            ev.append(dict(type='barrier', car=s, t=t, speed_kmh=round(v * 3.6, 1)))
            if s == 'A': self.calls.append(ev[-1])
        return ev

    def _referee_pair(self, t):
        d, ev = self.data, []
        touch = any({d.contact[i].geom1, d.contact[i].geom2} == {self.box['A'], self.box['B']} for i in range(d.ncon))
        A, B = self.st['A'], self.st['B']
        gap = B['prog'] - A['prog']
        self.min_gap = min(self.min_gap, gap)
        if touch and not self.contact_prev:
            if gap > ALONGSIDE_M:
                fault, rule = 'A', 'car behind'
            elif gap < -ALONGSIDE_M:
                fault, rule = 'B', 'car behind'
            else:
                fault, rule = 'A', 'alongside: the defender holds its line'
            ev.append(dict(type='contact', t=t, at_fault='A' if fault == 'A' else 'opponent', rule=rule,
                           gap_m=round(gap, 2)))
            self.calls.append(ev[-1])
        self.contact_prev = touch
        if (self.passing and self.pass_k is None and -gap >= PASS_LEAD and not A['dnf'] and not A['limit_out']
                and self.unit_k - A['last_limit_k'] >= PASS_CLEAN_S / DT):
            self.pass_k = self.unit_k
            ev.append(dict(type='pass_complete', t=t, lead_m=round(-gap, 2)))
        return ev

    def _unit_end(self, t):
        A = self.st['A']
        why = None
        if self.passing:
            if self.pass_k is not None:
                why, won = 'pass complete', True
            elif any(e.get('type') == 'contact' and e['at_fault'] == 'opponent' for e in self.calls):
                why, won = 'contact: the defender at fault', True
            elif A['dnf']:
                why, won = A['dnf_why'] or 'barrier', False
            elif A['slow_k'] * DT >= STOP_S:
                why, won = 'stopped', False
            elif any(e.get('type') == 'contact' for e in self.calls):
                why, won = 'contact: the attacker at fault', False
            elif A['limits'] >= MAX_LIMITS:
                why, won = f'{MAX_LIMITS} track-limit calls', False
            elif self.two and (self.st['B']['prog'] >= DEF_LAPS * self.tr.length or self.st['B']['dnf']):
                why, won = f'the defender completed {DEF_LAPS} laps', False
            elif not self.two and A['prog'] >= DEF_LAPS * self.tr.length:     # a practice world without a defender
                why, won = f'you drove {DEF_LAPS} laps (no defender on the course)', False
            elif t >= min(MAX_ATTEMPT_S, DEF_LAPS * 2.5 * self.t_plan / PACE[self.level]):
                why, won = 'time limit', False
            if why is None:
                return []
            res = dict(unit=self.unit + 1, kind='attempt', passed=won, why=why, time_s=t,
                       min_gap_m=round(self.min_gap, 2), track_limits=A['limits'], calls=list(self.calls))
        else:
            if A['dnf']:
                why = f"{A['dnf_why'] or 'barrier'} (DNF)"
            elif A['slow_k'] * DT >= STOP_S:
                why = 'stopped'
            elif A['laps'] >= 2:
                why = 'two laps'
            elif t >= min(MAX_RUN_S, 2 * 1.8 * self.t_plan + 30):
                why = 'time limit'
            if why is None:
                return []
            valid = [x['time_s'] for x in A['lap_times'] if x['valid']]
            res = dict(unit=self.unit + 1, kind='run', why=why, time_s=t, laps=list(A['lap_times']),
                       best_valid_s=min(valid) if valid else None, dnf=A['dnf'], track_limits=A['limits'],
                       progress_m=round(max(0.0, A['prog']), 1), calls=list(self.calls),
                       yellow=dict(start_s_m=round(self.yellow[0], 1), length_m=YELLOW_LEN, limit_kmh=YELLOW_KMH)
                       if self.unit == 1 else None)
        self.results.append(res)
        self.flag = 'chequered'
        if (self.passing and res.get('passed')) or len(self.results) >= self.max_units:
            self.done = True
        else:
            self.awaiting_review = True
        return [dict(type='unit_over', **{k: v for k, v in res.items() if k != 'calls'})]

    def ready(self):
        if self.awaiting_review and not self.done:
            self.awaiting_review = False
            self.start_unit()

    # ------------------------------------------------------------------ scores
    def passed(self):
        return any(r.get('passed') for r in self.results)

    def scores(self):
        if self.passing:
            return {'A': int(self.passed()), 'B': sum(1 for r in self.results if not r.get('passed'))}
        # racing-full-3.2: the time trial's score is pace_score itself (an attempt's absolute score: a Championship
        # ranks by the mean over 3 attempts, the Open Arena by the mean with an interval), no longer the count of
        # valid laps; success (sport.toml [formats.time_trial]) = at least one valid lap = a score above FAIL_SCORE
        return {'A': self.continuous()}

    def continuous(self):
        """time_trial: T_plan / best valid lap (the reference plan's lap time over yours; the reference driver scores
        about 0.94, capped at 1.5), else the lap time cap's score FAIL_SCORE = 1 / CAP_LAPS (a failed attempt: no
        valid lap, whatever the reason: DNF, deleted laps, stopped, out of time); passing: 1 for a pass in attempt 1, 0.75 in
        attempt 2, else 0.5 x the best share of the 25 m gap closed in an attempt not lost by the attacker's fault
        (an at-fault contact, the barrier, track limits score 0)."""
        if self.passing:
            for r in self.results:
                if r.get('passed'):
                    return round(1.0 - 0.25 * (r['unit'] - 1), 6)
            best = max([min(1.0, max(0.0, (DEF_AHEAD - r['min_gap_m']) / DEF_AHEAD)) * (0.0 if r['why'] in FAULTS else 1.0)
                        for r in self.results] or [0.0])
            return round(0.5 * best, 6)
        valid = [r['best_valid_s'] for r in self.results if r['best_valid_s']]
        if valid:
            return round(min(1.5, self.t_plan / min(valid)), 6)
        return round(FAIL_SCORE, 6)

    # ------------------------------------------------------------------ state
    def digest(self):
        h = hashlib.sha256()
        h.update(np.asarray(self.data.qpos).tobytes()); h.update(np.asarray(self.data.qvel).tobytes())
        for s in self.seats:
            h.update(self.cars[s].state().tobytes())
        ref = dict(k=self.k, unit_k=self.unit_k, results=self.results, done=self.done, rev=self.awaiting_review,
                   st={s: {k: v for k, v in self.st[s].items()} for s in self.seats}, cmd=self.commands,
                   pass_k=self.pass_k, min_gap=round(self.min_gap, 9), calls=self.calls)
        h.update(json.dumps(ref, sort_keys=True, default=float).encode())
        return h.hexdigest()

    def render_state(self):
        mp, mq = [], []
        for s in self.seats:                                  # mocap order = body order: car_A wheels, car_B wheels
            p, q = self.cars[s].wheel_poses()
            mp += p.tolist(); mq += q.tolist()
        return {'qpos': np.asarray(self.data.qpos).tolist(), 'mocap_pos': mp, 'mocap_quat': mq}
