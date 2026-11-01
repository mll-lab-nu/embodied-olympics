"""The reference's walk-in shot: its data builder (low-11; agent R1 2026-10-31, moved into the sport by agent LV).

Builds `builtin_players.WALKIN_B64` (README "The walk-in shot"): low-11's check ball (8.4-8.6 m from the ring) is
beyond any standing throw, so the reference walks in to about 7 m and throws there. FALCON's response from the check
ball's standing state is deterministic: a fixed list of walking commands on the reference's 0.1 s tick, started PLACE_S
after the placement, ends in the same stance (relative to its start) from any placement, to 1e-4 m and rad; it depends
only on the phase of the start's tick (0-4 world steps after PLACE_S). So everything is measured offline in the
world itself (world.World(mode="solo"): the holder alone, the court, the hoop, the world's physics and events).
low-12: the joint sensors (bodies/sensing.py) are seeded by the match, so a match's walk ends a little elsewhere (6
seeds of one program: 2.5 x 4.5 cm and 3.8 deg apart, the legs up to 0.009 rad; the start phase moves it more): the
data are measured on one draw (the solo world's seed 1) and the reference re-aims for the pose it reaches as before;
--noise-draws K rolls every base throw and every grid point out whole also under K other draws (reseed: the copy's
sensors only) and marks a grid point unusable if any falls or slips; --val-noise 1 validates each placement in a world
of its own seed. low-12 v4 (agent BM2, 2026-11-01): the walk's end differs from match to match (feet 2-5 cm, yaw up to
0.15 rad), and the throw's wind-up, driving the legs to the throw's symmetric posture, turns the pelvis by an amount set
by the feet: from one walk's grid the crossing lands 0.34 m sd sideways (BM's v3 data: 37 of 168 validated). So each
program gets a stance model (`stance`: STANCE_K walks, each its own noise, the crossing's shift as a linear function of
the measured feet; builtin_players.walkin_stance), the plan aims the grid at the ring moved by it and counts a hit under
the model's residual spread; the waist grid is +-0.09 rad (was +-0.04); design_to tries 13 more facings (the programs
round the defender's right ended 12-25 deg clockwise of their facing):

  program   per bin of the holder's facing error yerr (the bin centre YC, 0.05 rad wide; SIDE +1 / -1: round the
            defender's left / right) the designer walks a detour (pure pursuit, its commands recorded on the tick):
            out beside the defender's nominal spot (GUARD m in front of the holder, LAT 1 m off its line to the
            ring), then on to about R_TARGET m from the ring, walk 0 `brake` m early, SETTLE_TICKS standing; a search
            over (brake, B_aim) for an end stance with the ring D_END m away at about -8 deg (the throw table's
            middle; FALCON's stop turns the robot erratically, so a search, not a fit): `design_to`
  base      two throws of the throw table re-solved for the end stance of phase 0 (the closed-loop planner: one held
            rollout per candidate gives the ring-plane crossing for every release ms; Gauss-Newton on the waist's
            correction dl and the crouch gene c_a puts the range's flat point a few cm long of the ring's centre; P
            under the 2 ms jitter from exact flights, BallSim), each kept only if its full rollout makes the basket,
            stands 3 s and does not slip
  grid      per phase (0-4) and base: the centre re-solved for that phase's stance (`recenter`; a phase whose centre
            fails gets its own planned throws), then held rollouts on DL_GRID x CA_GRID round the centre, for every
            release ms within +-NW: the crossing (stance frame), the pelvis at the release, the largest grip force up
            to the release; every grid point's throw also rolled out whole (a fall within FULL_S s after the
            recovery, or a slip, marks the point unusable)
  stance    (low-12) STANCE_K walks in the bin (r 8.4-8.6, the angle +-0.6, a random phase, sensor seeds 5000 + k):
            their feet (bp.walkin_feet) and per base the crossing of that phase's grid-centre throw minus the grid's
            centre node; per base a ridge fit shift = J (feet - the grid walk's feet at that phase) + c, pooled over
            the phases, and its leave-one-out residual sd (meta programs[p]["stance"])
  check     validation placements in the bin (16 since v4; r 8.4-8.6, the angle +-0.6, a random phase, the hand's
            jitter seeded, --val-noise 1: sensor seed 1000 + it): the program replayed, the throw planned by the code
            that ships (builtin_players.walkin_stance + walkin_best on these data, as walkin_plan) and rolled out: a
            basket, two points, no slip, no fall within 1 s of the swing's end

The world, the throw (builtin_players.Throw, its gravity feed-forward) and the action layer are this repo's; the seat's
spec is the low level's (lowlevel/evaluator.skill_spec). Deterministic: the design, the replays, the grids and the full
checks (MuJoCo is bitwise reproducible on one build). NOT deterministic: the planner's search for the base throws (and
a phase's own throws) has a wall-clock budget (Planner budget_s), so under another load a rebuild may screen fewer or
more candidates and keep other base throws. `check` therefore re-derives an embedded (program, phase) block from the
embedded program and centre (its throw's genes and correction) and compares it with what ships.

The 2026-10-31 data (14 programs, bins -0.325..0.325): `bin` with the defaults here (R1's "v3": every grid point fully
rolled out, FULL_S 2.0, D_END 6.95, the grip forces) for 12 bins; the bins -0.125 and 0.125 (programs 4 and 9) are
R1's earlier "v2" build (D_END 7.05, full rollouts only at the centre and, at phase 0, the corners; program 4 without
grip forces, both without per-phase genes W_: their phases share the base's genes but c_a): `check` reproduces them
with --full centre (program 4: but for the grip forces G_ it now records; program 9 with --full all: two more grid
points of base 1 at phase 0 fall or slip in their full rollouts). Cost: one bin 13-18 min of one core (R1's batches
of 6 processes; the design 4-40 s, the planner's budget 4 min, 10 grids x 30 rollouts about 1 min each, 12
validations); `check` of one block (two bases) about 1 min, `design` 4-20 s.

    python3 walkin_build.py bin OUTPREFIX YC SIDE [--half 0.025] [--d-end 6.95] [--full all|centre] [--full-s 2.0]
                                             [--noise-draws K] [--val-noise 1]   (low-12: K extra draws of the joint
                                             sensors' noise in every full check; validations each with its own noise)
                                             one bin -> OUTPREFIX.npz (arrays) + OUTPREFIX.json (log, validation)
                                             [--robust-design K]  (low-12: the design try whose end stance is the
                                             most reproducible over K noise walks; --design-it K: that try alone)
    python3 walkin_build.py stance SRC DST [--stance-k 40] [--val-n 16] --val-noise 1
                                             low-12: a bin's grids (SRC.npz/json) + its stance model (the feet's shift
                                             of the crossing, STANCE_K walks) + the validation with it -> DST.*
    python3 walkin_build.py pack OUT.txt PREFIX...
                                             the WALKIN_B64 text of these bins, in this order (program i = the i-th);
                                             each program's name is its PREFIX as given; paste it into builtin_players
    python3 walkin_build.py check P PH [B] [--full all|centre] [--full-s 2.0]
                                             re-derive the embedded block (program P, phase PH, base B or both) and
                                             compare: the end stance, the path (phase 0), X_ F_ P_ G_ C_ W_
    python3 walkin_build.py design YC SIDE [--d-end 6.95]
                                             the design search; its commands against the embedded program of that bin
"""
from __future__ import annotations

import base64
import copy
import importlib.util
import io
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]  # the sport
REPO = HERE.parents[1]
for _p in (REPO / "framework", HERE, REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import mujoco  # noqa: E402

import builtin_players as bp  # noqa: E402
import world as W  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import parse_action  # noqa: E402

C = W.C
SPORT = load_plugin(str(HERE / "plugin.py"))
LAYER = SPORT.action_layer("low")
_ev = importlib.util.spec_from_file_location("bb3_walkin_build_eval", HERE / "lowlevel" / "evaluator.py")
_evm = importlib.util.module_from_spec(_ev)
_ev.loader.exec_module(_evm)
SPEC = _evm.skill_spec()  # the seat's spec (the low level's)
LEAD = float(SPEC["robot"].get("hand", {}).get("open_latency_s", 0.0))
TABLE = bp.throw_table(C.RIM_Z)
GRAV = bp.gravity()
JIT_MS = W.RELEASE_JITTER_S * 1000.0
RING_OK = 0.085  # m: (the planner's inexact score only) a crossing this close to the centre goes in clean

TICK = 5  # world steps per reference call (core/local.py every = 5; coach.py EVERY)
PLACE_STEPS = int(round(bp.PLACE_S / W.CONTROL_DT))  # 50
R0 = 8.5  # m: the nominal check ball (world.CHECK holder_r 8.4-8.6)
GUARD = 1.10  # m: the defender's nominal spot in front of the holder (world.CHECK guard_ahead)
SETTLE_TICKS = 15  # 1.5 s standing after walk 0, then the throw command
DL_GRID = (-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09)  # rad: the waist's correction round the centre (low-12, BM2:
# +-0.09, was +-0.04: the stance model moves the aim up to 0.3 m sideways and a match's walk ends +-5 deg off)
CA_GRID = (-0.025, 0.0, 0.025)  # the crouch gene c_a round the centre
NW = 16  # release ms window: n_c - NW .. n_c + NW
PHASES = 5
JMAX = 6  # ms: the jitter's window (+-3 sd)
D_END = 6.95  # m: the design's end distance (v3; v2 7.05)
FULL_S = 2.0  # s: a grid point's full rollout this long after the recovery (v3)
NOISE_SEEDS = (4243, 5243, 6243, 7243)  # low-12: the extra draws of the joint sensors' noise of the robustness checks
NOISE_DRAWS = 0  # low-12 (bin --noise-draws K): every base throw and grid point also rolled out whole under K of them
VAL_NOISE = False  # low-12 (bin --val-noise): each validation placement in a world of its own seed (its own noise)


# ------------------------------------------------------------------------------------------------ the world
class _M:
    def __init__(self, w):
        self.w = w

    def robot(self, seat):
        return seat


def clone(w):
    """An exact copy of the world (MuJoCo state, arbiters, FALCON's history, the referee's state). low-12: the robot
    library's output stage (bodies/servo.py Actuators, the PD's implicit damping of g1-7) writes each physics step's
    damping into a view of the model's actuator_biasprm; a deepcopy turns that view into an array of its own, so the
    copy's motors would keep the damping of the moment of the copy (a throw at the torque limit braked to a crawl):
    re-pointed at the copy's model."""
    memo = {id(m): m for m in list(sys.modules.values())}
    wc = copy.deepcopy(w, memo)
    for a in wc.arbs:
        act = getattr(a, "act", None)
        if act is not None and getattr(act, "implicit", False):
            flat = act.m.actuator_biasprm.reshape(-1)
            assert np.shares_memory(flat, act.m.actuator_biasprm)
            act._bias = (flat, act._bias[1])
    return wc


def reseed(wc, seed):
    """low-12: the copy's joint sensors drawn from another noise stream (bodies/sensing.py: (seed, the robot's role)):
    the same physical state, another draw of the sensors' noise (a match's noise is its own: the data must hold
    under any)."""
    for a in wc.arbs:
        sn = getattr(a, "sense", None)
        if sn is not None:
            sn.rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), sn.stream, 0x5E46])))
    return wc


def state(w):
    st = w.self_state("A1")
    st["t"] = round(w.t(), 3)
    return st


def send(w, body):
    """One act of A1 through the low level's action layer (its checks), as a seat's."""
    cmd = parse_action(LAYER, "A1", body, _M(w), {})
    r = w.command("A1", cmd)
    assert r == {}, r
    return r


def run_steps(w, n):
    for _ in range(int(n)):
        w.advance()
        if w.fallen["A1"] is not None:
            return False
    return True


def placed(yerr, r0=R0, ang=0.0, seed=1):
    """The solo world with the holder placed as a check ball's: r0 m from the ring at angle ang, facing it + yerr (the
    world's seed sets its joint sensors' noise, low-12)."""
    w = W.World(seed=int(seed), mode="solo")
    x, y = r0 * math.cos(ang), r0 * math.sin(ang)
    w.place("A1", x, y, math.atan2(-y, -x) + yerr)
    w.hand_ball("A1")
    mujoco.mj_forward(w.m, w.d)
    return w


def start_frame(st):
    p = st["pose"]
    return np.array([p["x"], p["y"]]), float(p["yaw"])


def to_frame(xy, origin, yaw):
    d = np.asarray(xy, float) - origin
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])


def flight(w, p, v, om, t_max=3.0):
    """The ball's free flight (the world's drag and Magnus, 1 ms semi-implicit Euler as MuJoCo's free body) from
    (p, v, angular velocity om): (crossing xy of the ring's plane on the way down, time to it, apex z) or (None, ..)."""
    mass = float(w.m.body_mass[w.bb])
    p, v, om = np.array(p, float), np.array(v, float), np.array(om, float)
    g = np.array([0.0, 0.0, -9.81])
    zmax = p[2]
    for k in range(int(t_max / 0.001)):
        f = -w.k_drag * np.linalg.norm(v) * v + w.k_magnus * np.cross(om, v)
        v = v + (f / mass + g) * 0.001
        q = p
        p = p + v * 0.001
        zmax = max(zmax, p[2])
        if q[2] >= C.RIM_Z > p[2] and v[2] < 0:
            fr = (q[2] - C.RIM_Z) / (q[2] - p[2])
            return q[:2] + fr * (p[:2] - q[:2]), (k + 1) * 0.001, zmax
        if p[2] < C.RIM_Z and v[2] < 0 and zmax < C.RIM_Z:
            return None, None, zmax
    return None, None, zmax


class BallSim:
    """The ball alone with the hoop (court.py's geoms and pairs, the world's options) and the world's ball forces
    (drag, Magnus) and made-basket test: the exact outcome of a free flight from a release state."""

    def __init__(self):
        xml = (f'<mujoco model="ballsim"><compiler angle="radian" autolimits="true"/>'
               f'<option timestep="{W.PHYS_DT:g}" integrator="implicitfast" cone="{W.FRICTION_CONE}"/><worldbody>'
               f'<geom name="floor" type="plane" size="{C.FLOOR_HALF:g} {C.FLOOR_HALF:g} 1" contype="{C.FLOOR_BIT}" '
               f'conaffinity="{C.ROBOT_MASK}" condim="3"/>{C.world_xml()}</worldbody>'
               f'<contact>{C.contact_xml()}</contact></mujoco>')
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        A = math.pi * C.BALL_R ** 2
        self.k_drag = 0.5 * C.AIR_RHO * C.BALL_CD * A
        self.k_magnus = C.MAGNUS_K * 0.5 * C.AIR_RHO * A * C.BALL_R
        self.bb = self.m.body("ball").id
        self.rim = {self.m.geom(f"rim{i}").id for i in range(C.RIM_SEGMENTS)}
        self.cache = {}

    def run(self, p, v, om, t_max=2.6):
        """(made, time of the basket or None, rim touched before)."""
        key = tuple(np.round(np.r_[p, v, om], 9))
        if key in self.cache:
            return self.cache[key]
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[0:3], d.qpos[3:7] = p, (1, 0, 0, 0)
        d.qvel[0:3], d.qvel[3:6] = v, om
        mujoco.mj_forward(m, d)
        from_below, rim, res = False, False, (False, None, False)
        for k in range(int(t_max / W.PHYS_DT)):
            vv = d.qvel[0:3]
            d.xfrc_applied[self.bb, :3] = -self.k_drag * float(np.linalg.norm(vv)) * vv + self.k_magnus * np.cross(
                d.qvel[3:6], vv)
            z0 = d.qpos[2]
            p0 = d.qpos[0:3].copy()
            mujoco.mj_step(m, d)
            for c in range(d.ncon):
                cc = d.contact[c]
                if cc.geom1 in self.rim or cc.geom2 in self.rim:
                    rim = True
            p1 = d.qpos[0:3]
            down = z0 >= C.RIM_Z > p1[2]
            up = z0 < C.RIM_Z <= p1[2]
            if down or up:
                fr = (z0 - C.RIM_Z) / (z0 - p1[2]) if z0 != p1[2] else 0.0
                inside = math.hypot(p0[0] + fr * (p1[0] - p0[0]), p0[1] + fr * (p1[1] - p0[1])) < C.RIM_R
                if up and inside:
                    from_below = True
                elif down and inside and not from_below:
                    res = (True, (k + 1) * W.PHYS_DT, rim)
                    break
                elif down and from_below:
                    from_below = False
            if p1[2] < C.RIM_Z - 0.6 and d.qvel[2] < 0:
                break
        self.cache[key] = res
        return res


_BALL: list = []


def ballsim():
    if not _BALL:
        _BALL.append(BallSim())
    return _BALL[0]


# ------------------------------------------------------------------------------------------------ the planner
class Planner:
    """Closed-loop aim on a copy of the world (cbtest/ub's upper bound, v3). A candidate = (table throw genes x, waist
    correction dl, release ms n). One 'held' rollout per (x, dl): the throw without its open event (the hand stays
    closed), the ball's state recorded at every physics step; a release at physics step N leaves with exactly the
    state recorded at N, so every n comes from one rollout. A slip (the grip force above GRIP_SLIP_N after the grip
    has settled) before N invalidates n. Per throw: the flat point of the range over the release time (the jitter
    costs least there), Gauss-Newton on (dl, c_a) to put it delta m long of the ring's centre; the best n by P(basket)
    under the jitter, each offset's flight run exactly (BallSim). Its budget is WALL time (budget_s)."""

    def __init__(self, w0, n_win=45, jmax=JMAX, verbose=False, exact=True, budget_s=150.0, p_stop=0.985):
        self.w0, self.n_win, self.jmax, self.verbose = w0, n_win, jmax, verbose
        self.exact, self.budget_s, self.p_stop = exact, budget_s, p_stop
        self.delta2 = 0.10
        self.delta = 0.06  # m: the flat point's target, long of the ring's centre (flat())
        self.w_res = 0.05  # screen: m of spread per m of the flat point's miss
        self.rollouts = 0
        st = state(w0)
        self.st = st
        self.r, self.bear = bp.ring_geometry(st, SPEC)
        self.q_start = np.array(st["joints"]["target"], float)
        self.q_start[:12] = np.array(st["joints"]["q"], float)[:12]
        jw = np.exp(-0.5 * (np.arange(-jmax, jmax + 1) / JIT_MS) ** 2)
        self.jw = jw / jw.sum()
        self.sense_seed = None  # low-12: a seed re-draws the copies' sensor noise (reseed), None: the world's own

    def _copy(self):
        wc = clone(self.w0)
        return wc if self.sense_seed is None else reseed(wc, self.sense_seed)

    def held(self, x, dl, n_hi):
        wc = self._copy()
        wc.hand_rng = None
        th = bp.Throw(x, waist_yaw=dl)
        cmd = th.command(self.q_start, SPEC, None, GRAV)
        rec = {}
        orig = wc._grip_events

        def hook():
            if wc.holder is not None:
                d = wc.d
                rec[wc.n] = (d.qpos[wc.bq:wc.bq + 3].copy(), d.qvel[wc.bv:wc.bv + 3].copy(),
                             d.qvel[wc.bv + 3:wc.bv + 6].copy(), wc.grip_force(),
                             (wc.k - wc.grip_k) * W.CONTROL_DT >= W.GRIP_SETTLE_S, wc.xy(0).copy())
            orig()

        wc._grip_events = hook
        n0 = wc.n
        send(wc, cmd)
        n_end = n0 + int(round((th.tau_s + (n_hi + self.jmax + 60) / 1000.0) / W.PHYS_DT))
        old = W.GRIP_SLIP_N
        W.GRIP_SLIP_N = 1e9  # held through: the slip is judged from the recorded grip force
        try:
            while wc.n < n_end and wc.fallen["A1"] is None and not (wc.stopped or wc.done):
                wc.advance()
        finally:
            W.GRIP_SLIP_N = old
        self.rollouts += 1
        return th, n0, rec, wc.fallen["A1"] is not None

    @staticmethod
    def release_step(th, n0, n, j=0):
        t_evt = round(th.tau_s + n / 1000.0 - LEAD, 3)
        return n0 + int(round((t_evt + W.HAND_OPEN_S + j / 1000.0) / W.PHYS_DT))

    def evaluate(self, x, dl, n_lo, n_hi):
        th, n0, rec, fell = self.held(x, dl, n_hi)
        slip_n = next((kk for kk in sorted(rec) if rec[kk][4] and rec[kk][3] > W.GRIP_SLIP_N), None)
        cross = {}
        for n in range(n_lo - self.jmax, n_hi + self.jmax + 1):
            N = self.release_step(th, n0, n)
            if N not in rec or (slip_n is not None and N > slip_n):
                cross[n] = None
                continue
            p, v, om, _, _, pel = rec[N]
            c, tf, _ = flight(self.w0, p, v, om)
            if c is None or v[2] <= 0:
                cross[n] = None
                continue
            u = -p[:2] / max(np.linalg.norm(p[:2]), 1e-9)
            lat = float(u[0] * c[1] - u[1] * c[0])  # + = left of the line to the ring
            lon = float(u @ c)
            cross[n] = dict(c=c, lat=lat, lon=-lon, rc=float(np.linalg.norm(c)), tf=tf, N=N, v=v, p=p, om=om,
                            two=bool(C.is_two_point(*pel)), L=float(np.linalg.norm(p[:2])))
        return dict(th=th, n0=n0, cross=cross, fell=fell, slip_n=slip_n)

    def score(self, ev, n, exact=True):
        P, m = 0.0, 0.0
        for kk, j in enumerate(range(-self.jmax, self.jmax + 1)):
            c = ev["cross"].get(n + j)
            if c is None:
                m += self.jw[kk] * 1.0
                continue
            m += self.jw[kk] * c["rc"]
            if not exact:
                P += self.jw[kk] * (c["rc"] < RING_OK)
            elif c["rc"] < 0.32:
                if "made" not in c:
                    c["made"] = ballsim().run(c["p"], c["v"], c["om"])[0]
                P += self.jw[kk] * c["made"]
        return P, m

    @staticmethod
    def flat_point(ev, n_lo, n_hi):
        """The release ms where the range is stationary over a run of valid n (the smallest slope); None if fewer
        than 3 such n."""
        cr = ev["cross"]
        ok = [n for n in range(n_lo, n_hi + 1) if cr.get(n) is not None and cr.get(n - 2) is not None
              and cr.get(n + 2) is not None]
        if len(ok) < 3:
            return None
        slope = {n: (cr[n + 2]["lon"] - cr[n - 2]["lon"]) / 4.0 for n in ok}
        return min(ok, key=lambda n: abs(slope[n]) + 0.002 * abs(cr[n]["lon"]))

    def candidates(self, d_lo=-1.0, d_hi=0.5, dl_max=0.2):
        by = {}
        for e in TABLE:
            if e["rate"] < 0.85 or not d_lo <= e["D"] - self.r <= d_hi:
                continue
            dl = bp.wrap(self.bear - math.radians(e["B"])) / bp.B_GAIN
            if abs(dl) > dl_max:
                continue
            key = tuple(np.round(e["x"], 6))
            cost = abs(dl) / 0.05 + abs(e["D"] - self.r) / 0.25 - (e["rate"] - 0.9) / 0.03
            if key not in by or cost < by[key][0]:
                by[key] = (cost, e, dl)
        return sorted(by.values(), key=lambda t: t[0])

    def flat(self, x, dl):
        """One rollout of genes x with the waist correction dl: (residual (lat, lon + delta) at the flat point, its n,
        the evaluation) or (None, None, ev). lon > 0: short of the centre. The flat point is the range's maximum over
        the release time, so the jitter only shortens the shot: the target is the flat point delta m LONG."""
        nt = int(self.n_tab)
        ev = self.evaluate(x, dl, nt - self.n_win, nt + self.n_win)
        nf = self.flat_point(ev, nt - self.n_win, nt + self.n_win)
        if nf is None:
            return None, None, ev
        c = ev["cross"][nf]
        return np.array([c["lat"], c["lon"] + self.delta]), nf, ev

    def spread(self, ev, nf):
        """The RMS distance (m) of the crossing from the flat point's under the release jitter (None: a release
        missing)."""
        c0 = ev["cross"].get(nf)
        acc = 0.0
        for kk, j in enumerate(range(-self.jmax, self.jmax + 1)):
            c = ev["cross"].get(nf + j)
            if c is None:
                return None
            acc += self.jw[kk] * float(np.sum((c["c"] - c0["c"]) ** 2))
        return math.sqrt(acc)

    def finish(self, e, x, dl, nf, ev, it):
        sc = [(self.score(ev, n, exact=self.exact), n) for n in range(nf - 8, nf + 9)
              if ev["cross"].get(n) is not None and ev["cross"][n]["rc"] < 0.35]
        if not sc:
            return None
        (Pb, mb), nb = max(sc, key=lambda t: (t[0][0], -t[0][1]))
        cb = ev["cross"][nb]
        return dict(e=e, x=np.array(x, float), dl=dl, n=nb, P=Pb, mrc=mb, lat=cb["lat"], lon=cb["lon"],
                    two=cb["two"], fell=ev["fell"], slip_n=ev["slip_n"], iters=it, ca=float(x[0]), ca0=float(e["x"][0]))

    def plan(self, n_screen=40, n_refine=8, max_newton=4, tol=0.015):
        """Screen n_screen table throws by one rollout each (the flat point's miss), then Gauss-Newton on dl (lateral)
        and c_a (range) for the n_refine best until the flat point is on target; the best P wins; stop at p_stop."""
        t0 = time.time()
        cands = self.candidates()[:n_screen]
        scr = []
        for cost, e, dl in cands:
            if time.time() - t0 > self.budget_s * 0.4:
                break
            self.n_tab = e["n"]
            r, nf, ev = self.flat(e["x"], dl)
            if r is None or ev["fell"]:
                continue
            sp = self.spread(ev, nf)
            if sp is None:
                continue
            scr.append((sp + self.w_res * (abs(r[1]) + 0.3 * abs(r[0])), e, dl, r, nf, ev, sp))
        scr.sort(key=lambda t: t[0])
        self.tried = len(cands)
        out = []
        for s0, e, dl0, r0, nf0, ev0, _sp in scr[:n_refine]:
            if time.time() - t0 > self.budget_s:
                break
            self.n_tab = e["n"]
            x = np.array(e["x"], float)
            o = self.finish(e, x, dl0, nf0, ev0, 0) if np.abs(r0).max() < 0.06 else None
            if o:
                o["delta"] = self.delta
                out.append(o)
            L = float(ev0["cross"][nf0]["L"])
            dl1 = dl0 - r0[0] / (L * bp.B_GAIN)  # the lateral step (the waist's model), then the range probe on c_a
            r1, nf1, ev1 = self.flat(x, dl1)
            if r1 is None:
                continue
            dca = 0.04 if x[0] < 0.5 else -0.04
            x2 = x.copy()
            x2[0] += dca
            r2, nf2, ev2 = self.flat(x2, dl1)
            J = np.zeros((2, 2))
            J[:, 0] = (r1 - r0) / (dl1 - dl0) if abs(dl1 - dl0) > 1e-3 else np.array([-L * bp.B_GAIN, 0.0])
            if r2 is None:
                cur = (dl1, x.copy(), r1, nf1, ev1)
                J[:, 1] = np.array([0.0, -5.0])
            else:
                J[:, 1] = (r2 - r1) / dca
                cur = (dl1, x2, r2, nf2, ev2)
            it = 1 if r2 is None else 2  # (the steps so far: the record's iters)
            for _ in range(max_newton):
                dlc, xc, rc_, nfc, evc = cur
                if np.abs(rc_).max() < tol:
                    break
                try:
                    du = -np.linalg.solve(J, rc_)
                except np.linalg.LinAlgError:
                    break
                du[0] = float(np.clip(du[0], -0.08, 0.08))
                du[1] = float(np.clip(du[1], -0.15, 0.15))
                for _half in range(3):
                    xn = xc.copy()
                    xn[0] = float(np.clip(xc[0] + du[1], 0.0, 1.0))
                    dln = dlc + du[0]
                    rn, nfn, evn = self.flat(xn, dln)
                    if rn is not None:
                        break
                    du = du / 2
                it += 1
                if rn is None:
                    break
                dv = np.array([dln - dlc, xn[0] - xc[0]])
                if np.linalg.norm(dv) > 1e-6:
                    J = J + np.outer((rn - rc_) - J @ dv, dv) / float(dv @ dv)  # Broyden
                cur = (dln, xn, rn, nfn, evn)
            dlc, xc, rc_, nfc, evc = cur
            o = self.finish(e, xc, dlc, nfc, evc, it)
            if o:
                o["delta"] = self.delta
                out.append(o)
            # one more step to a longer target (delta2): kept if its P is better
            if o and o["P"] < self.p_stop and np.abs(rc_).max() < 0.03 and time.time() - t0 < self.budget_s:
                d0 = self.delta
                self.delta = self.delta2
                rr = rc_ + np.array([0.0, self.delta2 - d0])
                try:
                    du = -np.linalg.solve(J, rr)
                    xn = xc.copy()
                    xn[0] = float(np.clip(xc[0] + float(np.clip(du[1], -0.15, 0.15)), 0.0, 1.0))
                    dln = dlc + float(np.clip(du[0], -0.08, 0.08))
                    rn, nfn, evn = self.flat(xn, dln)
                    if rn is not None:
                        o2 = self.finish(e, xn, dln, nfn, evn, it + 1)
                        if o2:
                            o2["delta"] = self.delta2
                            out.append(o2)
                except np.linalg.LinAlgError:
                    pass
                self.delta = d0
            good = [q for q in out if q["two"] and not q["fell"]]
            if good and max(q["P"] for q in good) >= self.p_stop:
                break
        out = [q for q in out if q["two"] and not q["fell"]]
        out.sort(key=lambda q: (-q["P"], q["mrc"]))
        return out, time.time() - t0

    def full(self, o, j=0, extra_s=3.0):
        """A full rollout of plan o with the release offset j ms: (basket, fell, slipped, release event)."""
        wc = self._copy()
        wc.hand_rng = None
        th = bp.Throw(o["x"], waist_yaw=o["dl"])
        cmd = th.command(self.q_start, SPEC, o["n"] + j, GRAV)
        t_cmd = wc.t()
        send(wc, cmd)
        t_hand = t_cmd + th.t_rec + bp.HANDOVER_S
        handed = False
        while wc.t() < t_cmd + th.t_rec + extra_s and not (wc.stopped or wc.done):
            wc.advance()
            if not handed and wc.t() >= t_hand - 1e-9 and not (wc.stopped or wc.done):
                if wc.fallen["A1"] is None:
                    send(wc, {"type": "walk", "v": [0.0, 0.0, 0.0]})
                handed = True
        self.rollouts += 1
        evs = wc.events
        rel = next((e for e in evs if e["ev"] == "release"), None)
        return dict(basket=any(e["ev"] == "basket" for e in evs),
                    fell=any(e["ev"] == "fall" and e.get("robot") == "A1" for e in evs),
                    slipped=bool(rel and rel["slipped"]), rel=rel)


# ------------------------------------------------------------------------------------------------ the program
def design(yerr, side, r0=R0, r_target=7.05, lat=1.0, vmax=0.8, B_aim=-14.0, brake=0.25, kz=1.6, max_ticks=60):
    """The detour walk for a holder at r0 facing the ring + yerr, the defender at its nominal spot GUARD m towards the
    ring, on side +1 (left) / -1 (right), its commands only at ticks: (the program [[tick, vx, vy, wz], ..., the last
    one walk 0], the path: the pelvis xy per tick in the start frame); (None, path) if it fell."""
    w = placed(yerr, r0)
    run_steps(w, PLACE_STEPS)
    st0 = state(w)
    o, y0 = start_frame(st0)
    p_h = w.xy(0).copy()
    g = p_h * (r0 - GUARD) / r0
    ug = -g / np.linalg.norm(g)
    ng = np.array([-ug[1], ug[0]])
    s = float(side)
    Wp = g + s * lat * ng
    a_g = math.atan2(g[1], g[0])
    a_t = a_g - s * math.asin(lat / r_target)
    T = np.array([r_target * math.cos(a_t), r_target * math.sin(a_t)])
    face = math.atan2(-T[1], -T[0]) - math.radians(B_aim)
    prog, path, last, leg = [], [], None, 0
    for tick in range(max_ticks):
        st = state(w)
        p = np.array([st["pose"]["x"], st["pose"]["y"]])
        yaw = st["pose"]["yaw"]
        path.append(to_frame(p, o, y0).tolist())
        if leg == 0 and (s * np.dot(p - g, ng) >= 0.85 * lat or np.dot(p - g, -ug) < -0.2):
            leg = 1
        if leg == 1 and float(np.hypot(*p)) - r_target < brake:
            break
        tgt = Wp if leg == 0 else T
        e = tgt - p
        v = e / max(float(np.hypot(*e)), 1e-9) * vmax
        c, s_ = math.cos(yaw), math.sin(yaw)
        vx, vy = c * v[0] + s_ * v[1], -s_ * v[0] + c * v[1]
        k = min(1.0, (0.8 if vx > 0 else 0.4) / max(abs(vx), 1e-9), 0.4 / max(abs(vy), 1e-9))
        vx, vy = vx * k, vy * k
        if leg == 1:
            f_now = face
        else:
            wgt = float(np.clip(s * np.dot(p - g, ng) / lat, 0.0, 1.0))
            md = math.atan2(e[1], e[0])
            f_now = md + wgt * bp.wrap(face - md)
        cmd = [round(float(vx), 2), round(float(vy), 2), round(float(np.clip(kz * bp.wrap(f_now - yaw), -0.8, 0.8)), 2)]
        if cmd != last:
            send(w, {"type": "walk", "v": cmd})
            prog.append([tick] + cmd)
            last = cmd
        if not run_steps(w, TICK):
            return None, path
    prog.append([tick, 0.0, 0.0, 0.0])
    return prog, path


def replay(prog, yerr, phase, r0=R0, ang=0.0, w=None):
    """The program from the check ball's standing state, started `phase` world steps after PLACE_S: (the world at the
    throw command's tick, SETTLE_TICKS after the last command; the start state; the path per tick); world None: a
    fall."""
    w = w or placed(yerr, r0, ang)
    run_steps(w, PLACE_STEPS + phase)
    st0 = state(w)
    o, y0 = start_frame(st0)
    cmds = {int(c[0]): c[1:] for c in prog}
    end_tick = int(prog[-1][0]) + SETTLE_TICKS
    path = []
    for tick in range(end_tick):
        if tick in cmds:
            send(w, {"type": "walk", "v": [float(v) for v in cmds[tick]]})
        path.append(to_frame(w.xy(0), o, y0).tolist())
        if not run_steps(w, TICK):
            return None, st0, path
    return w, st0, path


def end_delta(st0, st):
    o, y0 = start_frame(st0)
    return to_frame([st["pose"]["x"], st["pose"]["y"]], o, y0).tolist() + [bp.wrap(st["pose"]["yaw"] - y0)]


def end_spread(prog, yc, f0, half=0.025, K=8, seed0=7000):
    """low-12: how reproducible a program's end stance is under the joint sensors' noise: K walks of it (placements in
    the bin, random start phases, sensor seeds seed0 + k) -> the spread of their end feet (bp.walkin_feet) relative to
    f0: (the feet's yaw sd, the feet's stagger sd, falls); the throw's crossing follows the feet (stance_model)."""
    rng = np.random.default_rng(seed0 + int(abs(yc) * 1000))
    F, falls = [], 0
    for k in range(K):
        yerr = float(rng.uniform(yc - half, yc + half))
        r0, ang, ph = float(rng.uniform(8.4, 8.6)), float(rng.uniform(-0.6, 0.6)), int(rng.integers(0, PHASES))
        w = placed(yerr, r0, ang, seed=seed0 + k)
        w, _, _ = replay(prog, yerr, ph, r0, ang, w=w)
        if w is None:
            falls += 1
            continue
        F.append(bp.walkin_feet(state(w)) - f0)
    if len(F) < 2:
        return 1.0, 1.0, falls
    F = np.array(F)
    return float(np.hypot(F[:, 2].std(), F[:, 5].std())), float(np.std(F[:, 0] - F[:, 3])), falls


ROBUST_D, ROBUST_B = 0.25, 10.0  # m, deg: the end stances a robust design search accepts (then the least spread)


def design_to(yerr, side, D_end=D_END, B_end=-8.0, tolD=0.06, tolB=4.0, r0=R0, verbose=False, only=None, robust=0,
              tries=((0.35, -8.0), (0.35, -14.0), (0.35, -2.0), (0.30, -18.0), (0.40, 2.0), (0.30, -11.0), (0.40, -5.0),
                     (0.35, -20.0), (0.35, 4.0), (0.45, -8.0), (0.35, 8.0), (0.35, 12.0), (0.30, 8.0), (0.40, 8.0),
                     (0.35, 16.0), (0.30, 14.0), (0.40, 12.0), (0.30, 4.0), (0.30, 6.0), (0.35, 6.0), (0.30, 10.0),
                     (0.35, 10.0), (0.30, 2.0))):
    """A search over design()'s stop rule (brake) and facing (B_aim) for a program whose end stance (phase 0, its
    pelvis) has the ring within tolD of D_end m and tolB of B_end deg: the first within both, else the closest.
    (low-12, BM2: the last 13 facings, 2-16 deg: the programs round the defender's right (side +1) ended 12-25 deg
    clockwise of their facing, the ring at -16..-25 deg with the first 10: base throws with 0.1-0.2 rad of waist.)
    robust K (low-12 v4b, BM2): every try is designed; among those whose end has the ring within ROBUST_D of D_end and
    ROBUST_B of B_end, the one whose end stance is the most reproducible under the sensors' noise (end_spread over K
    walks: the feet's yaw sd + stagger sd; v4: the side +1 programs picked by the cost alone spread 3-5x more than
    other tries of the same bin and validated 0-12 of 16); none acceptable: the cost's pick."""
    best, cands = None, []
    for it, (brake, B_aim) in enumerate(tries):
        if only is not None and it != only:  # (bin --design-it K: that try alone)
            continue
        prog, _ = design(yerr, side, r0=r0, brake=brake, B_aim=B_aim)
        if prog is None:
            continue
        w, st0, path = replay(prog, yerr, 0, r0)
        if w is None:
            continue
        r, bear = bp.ring_geometry(state(w), SPEC)
        eD, eB = r - D_end, math.degrees(bear) - B_end
        if verbose:
            print("  design it", it, "brake %.3f B_aim %.2f -> D %.3f B %.2f" % (brake, B_aim, r, math.degrees(bear)),
                  flush=True)
        cost = abs(eD) / tolD + abs(eB) / tolB
        info = dict(brake=brake, B_aim=B_aim, D=r, B=math.degrees(bear), it=it)
        if best is None or cost < best[0]:
            best = (cost, prog, info)
        if robust and abs(eD) <= ROBUST_D and abs(eB) <= ROBUST_B:
            cands.append((prog, info, bp.walkin_feet(state(w))))
        if not robust and abs(eD) <= tolD and abs(eB) <= tolB:
            break
    if robust and cands:
        scored = []
        for prog, info, f0 in cands:
            ys, ss, falls = end_spread(prog, yerr, f0, K=robust)
            info = dict(info, yaw_sd=round(ys, 5), stag_sd=round(ss, 5), spread_falls=falls)
            if verbose:
                print("  spread it", info["it"], "yaw sd %.4f stagger sd %.4f falls %d" % (ys, ss, falls), flush=True)
            scored.append((falls, ys + ss, prog, info))
        scored.sort(key=lambda t: (t[0], t[1]))
        return scored[0][2], dict(scored[0][3], robust=robust, candidates=[t[3] for t in scored])
    return best[1], best[2]


# ------------------------------------------------------------------------------------------------ the grid
def grid_evaluate(pl, x, dl, n_lo, n_hi):
    """One held rollout of (x, dl): {n: (crossing xy world, flight s, pelvis xy world, release state, the largest grip
    force up to the release)} for the valid n (no slip before the release step, rising at the release, descending
    through the ring plane), the fall flag, the slip step."""
    th, n0, rec, fell = pl.held(x, dl, n_hi)
    slip_n = next((kk for kk in sorted(rec) if rec[kk][4] and rec[kk][3] > W.GRIP_SLIP_N), None)
    gmax, g = {}, 0.0  # the largest grip force (the grip settled) up to each physics step
    for kk in sorted(rec):
        if rec[kk][4]:
            g = max(g, float(rec[kk][3]))
        gmax[kk] = g
    out = {}
    for n in range(n_lo, n_hi + 1):
        N = pl.release_step(th, n0, n)
        if N not in rec or (slip_n is not None and N > slip_n):
            continue
        p, v, om, _, _, pel = rec[N]
        c, tf, _ = flight(pl.w0, p, v, om)
        if c is None or v[2] <= 0:
            continue
        out[n] = (np.asarray(c, float), float(tf), np.asarray(pel, float), np.r_[p, v], gmax.get(N, 0.0))
    return out, bool(fell), slip_n


def grid_rollouts(w_end, x0, dl0, n0, dl_grid=DL_GRID, ca_grid=CA_GRID, nw=NW):
    """Held rollouts of genes x0 (c_a = x0[0] + ca) with the waist dl0 + dl from the end stance: the crossing points
    X (stance frame, m) per (dl, ca, n), NaN where invalid, the pelvis at the release P, the flight time TF, the
    release state REL, the grip force GF (per (dl, ca, n)), the fall flags per (dl, ca)."""
    pl = Planner(w_end)
    o, yaw = start_frame(pl.st)
    shp = (len(dl_grid), len(ca_grid), 2 * nw + 1)
    X = np.full(shp + (2,), np.nan)
    P = np.full(shp + (2,), np.nan)
    TF = np.full(shp, np.nan)
    REL = np.full(shp + (6,), np.nan)
    GF = np.full(shp, np.nan)
    fell = np.zeros(shp[:2], bool)
    for i, dl in enumerate(dl_grid):
        for j, ca in enumerate(ca_grid):
            x = np.array(x0, float)
            x[0] = float(np.clip(x[0] + ca, 0.0, 1.0))
            ev, fl, _ = grid_evaluate(pl, x, dl0 + dl, n0 - nw, n0 + nw)
            fell[i, j] = fl
            for k, n in enumerate(range(n0 - nw, n0 + nw + 1)):
                if n in ev:
                    c, tf, pel, rel, gf = ev[n]
                    GF[i, j, k] = gf
                    X[i, j, k] = to_frame(c, o, yaw)
                    P[i, j, k] = to_frame(pel, o, yaw)
                    TF[i, j, k] = tf
                    REL[i, j, k] = rel
    return dict(X=X, P=P, TF=TF, REL=REL, GF=GF, fell=fell, rollouts=pl.rollouts)


def full_check(w_end, x, dl, n, js=(0, -2, 2), extra_s=3.0, noise=0):
    """Full rollouts of the throw (x, dl, n) at the release offsets js; with noise > 0 also at offset 0 under that
    many other draws of the joint sensors' noise (NOISE_SEEDS; low-12: rows with "noise")."""
    pl = Planner(w_end)
    o = dict(x=np.asarray(x, float), dl=float(dl), n=int(n))
    out = []
    for j in js:
        fr = pl.full(o, j, extra_s=extra_s)
        out.append(dict(j=j, basket=fr["basket"], fell=fr["fell"], slipped=fr["slipped"],
                        at=None if fr["rel"] is None else fr["rel"]["at"]))
    for s_ in NOISE_SEEDS[:noise]:
        pl.sense_seed = s_
        fr = pl.full(o, 0, extra_s=extra_s)
        out.append(dict(j=0, noise=s_, basket=fr["basket"], fell=fr["fell"], slipped=fr["slipped"],
                        at=None if fr["rel"] is None else fr["rel"]["at"]))
    pl.sense_seed = None
    return out


def recenter(w_end, x, dl, n, iters=3, tol=0.02, delta=0.06):
    """Gauss-Newton (the planner's) on (dl, c_a) so that the throw's flat point lies delta m long of the ring's centre
    from this end stance: (x, dl, n_flat, residual) or None."""
    pl = Planner(w_end)
    pl.delta = delta
    pl.n_tab = int(n)
    x = np.array(x, float)
    r0, nf0, ev0 = pl.flat(x, dl)
    if r0 is None:
        return None
    seen = [(float(np.abs(r0).max()), x.copy(), float(dl), int(nf0), r0)]
    L = float(ev0["cross"][nf0]["L"])
    dl1 = dl - r0[0] / (L * bp.B_GAIN)
    r1, nf1, _ = pl.flat(x, dl1)
    if r1 is None:
        return seen[0][1:]
    seen.append((float(np.abs(r1).max()), x.copy(), float(dl1), int(nf1), r1))
    dca = 0.03 if x[0] < 0.5 else -0.03
    x2 = x.copy()
    x2[0] += dca
    r2, nf2, _ = pl.flat(x2, dl1)
    J = np.zeros((2, 2))
    J[:, 0] = (r1 - r0) / (dl1 - dl) if abs(dl1 - dl) > 1e-3 else np.array([-L * bp.B_GAIN, 0.0])
    if r2 is None:
        J[:, 1] = np.array([0.0, -5.0])
        cur = (dl1, x.copy(), r1, nf1)
    else:
        J[:, 1] = (r2 - r1) / dca
        cur = (dl1, x2, r2, nf2)
        seen.append((float(np.abs(r2).max()), x2.copy(), float(dl1), int(nf2), r2))
    for _ in range(iters):
        dlc, xc, rc, nfc = cur
        if np.abs(rc).max() < tol:
            break
        try:
            du = -np.linalg.solve(J, rc)
        except np.linalg.LinAlgError:
            break
        du[0] = float(np.clip(du[0], -0.08, 0.08))
        du[1] = float(np.clip(du[1], -0.15, 0.15))
        xn = xc.copy()
        xn[0] = float(np.clip(xc[0] + du[1], 0.0, 1.0))
        dln = dlc + du[0]
        rn, nfn, _ = pl.flat(xn, dln)
        if rn is None:
            break
        dv = np.array([dln - dlc, xn[0] - xc[0]])
        if np.linalg.norm(dv) > 1e-6:
            J = J + np.outer((rn - rc) - J @ dv, dv) / float(dv @ dv)
        cur = (dln, xn, rn, nfn)
        seen.append((float(np.abs(rn).max()), xn.copy(), float(dln), int(nfn), rn))
    best = min(seen, key=lambda s: s[0])
    return best[1], best[2], best[3], best[4]


CI, CJ = len(DL_GRID) // 2, len(CA_GRID) // 2
CORNERS = [(0, 0), (0, len(CA_GRID) - 1), (len(DL_GRID) - 1, 0), (len(DL_GRID) - 1, len(CA_GRID) - 1)]


def build_grid(wph, ph, o, full_all=True, full_s=FULL_S, log=None, key=""):
    """The grid round centre o (x, dl, n) at phase ph: its arrays as the bin's npz stores them (float32) and the centre's
    quality (the valid fraction of the centre's release ms within +-6 of n; 0 if the centre falls). full_all: every
    grid point's throw rolled out whole (a fall within full_s s or a slip marks it); else the centre, and at phase 0
    the corners."""
    g = grid_rollouts(wph, o["x"], o["dl"], o["n"])
    fell = g["fell"].copy()
    pts = [(i, j) for i in range(len(DL_GRID)) for j in range(len(CA_GRID))] if full_all else \
        [(CI, CJ)] + (CORNERS if ph == 0 else [])
    for (i, j) in pts:
        x = np.array(o["x"], float)
        x[0] = float(np.clip(x[0] + CA_GRID[j], 0.0, 1.0))
        if not np.isfinite(g["X"][i, j, :, 0]).any():
            continue
        k = int(np.nanargmin(np.where(np.isfinite(g["X"][i, j, :, 0]), np.abs(np.arange(2 * NW + 1) - NW), 99)))
        fc = full_check(wph, x, o["dl"] + DL_GRID[i], o["n"] + k - NW, js=(0,), extra_s=full_s, noise=NOISE_DRAWS)
        if log is not None:
            log[f"{key}_{i}_{j}"] = fc
        if any(f["fell"] or f["slipped"] for f in fc):  # (low-12: under every noise draw too)
            fell[i, j] = True
    arr = {k: g[k].astype(np.float32) for k in ("X", "P", "TF", "REL", "GF")}
    arr["fell"] = fell
    arr["C"] = np.r_[o["dl"], o["x"][0], o["n"]]
    arr["W"] = np.asarray(o["x"], float)
    q = 0.0 if fell[CI, CJ] else float(np.isfinite(g["X"][CI, CJ, NW - 6:NW + 7, 0]).mean())
    return arr, q


# ------------------------------------------------------------------------------------------------ the stance model
STANCE_K = 40  # low-12: the training walks of a program's stance model (placements in the bin, each its own noise)
STANCE_LAM = 1e-4  # its ridge on the 6 feet features (m, rad; not on the intercept)
STANCE_SEED0 = 5000  # their sensor seeds STANCE_SEED0 + k (the validation's are 1000 + it: disjoint)
STANCE_OUTLIER = 0.6  # m: a training walk whose crossing lands farther from the grid's is left out of the fit (v4: in
# bin -0.225 such walks landed 0.8-1.2 m off, a discrete other outcome, and a few at a broken phase grid 40 m off)


def stance_model(prog, yc, side, half, dd, K=STANCE_K, lam=STANCE_LAM, log=None):
    """low-12: the program's stance model (builtin_players.walkin_stance). The grids hold the throw's crossing in the
    pelvis frame of one walk (seed 1, per phase); another match's walk ends on other feet, and the throw's wind-up
    turns the pelvis by an amount set by them. K walks (a placement in the bin, a random start phase, the sensors'
    own seed): their feet f (bp.walkin_feet: the measured legs' kinematics) and, per base, the crossing of that
    phase's grid-centre throw minus the grid's centre node; per base a ridge fit offset = J (f - f_grid[phase]) + c
    pooled over the phases, its leave-one-out residual sd (the planner's spread). dict(fg, coef, sd, n, raw_sd,
    mean) for the program's meta."""
    nb = len(dd["meta"]["programs"][0]["base"])
    nw = int(dd["meta"]["nw"])
    fg = []
    for ph in range(PHASES):
        wg, _, _ = replay(prog, yc, ph)
        fg.append(bp.walkin_feet(state(wg)))
    rows = []
    rng = np.random.default_rng(9000 + int(abs(yc) * 1000) + (7 if side > 0 else 3))
    for k in range(K):
        yerr = float(rng.uniform(yc - half, yc + half))
        r0 = float(rng.uniform(8.4, 8.6))
        ang = float(rng.uniform(-0.6, 0.6))
        ph = int(rng.integers(0, PHASES))
        w = placed(yerr, r0, ang, seed=STANCE_SEED0 + k)
        w, _, _ = replay(prog, yerr, ph, r0, ang, w=w)
        if w is None:
            continue
        f = bp.walkin_feet(state(w))
        row = dict(k=k, ph=ph, f=f.tolist(), off={})
        for b in range(nb):
            X, F, _, _ = bp._walkin_grid(dd, 0, ph, b)
            xg = X[CI, CJ, nw]
            if not np.isfinite(xg[0]) or F[CI, CJ]:  # (a centre the planner may not use: no sample)
                continue
            cdl, cca, cn = (float(v) for v in dd["a"][f"C_0_{ph}_{b}"])
            wk = f"W_0_{ph}_{b}"
            x = np.array(dd["a"][wk] if wk in dd["a"] else dd["meta"]["programs"][0]["base"][b]["x"], float)
            x[0] = float(np.clip(cca, 0.0, 1.0))
            n = int(round(cn))
            pl = Planner(w)
            o, yaw = start_frame(pl.st)
            ev, _, _ = grid_evaluate(pl, x, cdl, n, n)
            if n in ev:
                off = to_frame(ev[n][0], o, yaw) - xg
                if float(np.hypot(*off)) <= STANCE_OUTLIER:
                    row["off"][b] = off.tolist()
                else:  # another outcome (the walk or the wind-up stepped): not a linear effect of the feet
                    row.setdefault("outlier", {})[b] = np.round(off, 3).tolist()
        rows.append(row)
    out = dict(fg=[np.round(v, 6).tolist() for v in fg], coef=[], sd=[], n=[], raw_sd=[], mean=[])
    reg = np.diag([1.0] * 6 + [0.0]) * lam
    for b in range(nb):
        S = [r for r in rows if b in r["off"]]
        if len(S) < 12:
            out["coef"].append(None)
            out["sd"].append(None)
            out["n"].append(len(S))
            out["raw_sd"].append(None)
            out["mean"].append(None)
            continue
        Xf = np.array([np.r_[np.asarray(r["f"]) - fg[r["ph"]], 1.0] for r in S])
        Y = np.array([r["off"][b] for r in S])
        coef = np.linalg.solve(Xf.T @ Xf + reg, Xf.T @ Y)
        loo = []
        for i in range(len(S)):
            m = np.ones(len(S), bool)
            m[i] = False
            ci = np.linalg.solve(Xf[m].T @ Xf[m] + reg, Xf[m].T @ Y[m])
            loo.append(Y[i] - Xf[i] @ ci)
        loo = np.array(loo)
        out["coef"].append(np.round(coef, 6).tolist())
        out["sd"].append(np.round(loo.std(0), 4).tolist())
        out["n"].append(len(S))
        out["raw_sd"].append(np.round(Y.std(0), 4).tolist())
        out["mean"].append(np.round(Y.mean(0), 4).tolist())
        out.setdefault("outliers", []).append(sum(1 for r in rows if b in r.get("outlier", {})))
        print(f"stance base {b}: n {len(S)} raw sd {out['raw_sd'][-1]} mean {out['mean'][-1]} loo sd {out['sd'][-1]}",
              flush=True)
    if log is not None:
        log["stance_rows"] = rows
    return out


# ------------------------------------------------------------------------------------------------ the data's format
def mm(a):
    """float m (NaN: none) -> int16 mm (-32768)."""
    a = np.asarray(a, float)
    out = np.round(a * 1000.0)
    out[~np.isfinite(a)] = -32768
    return np.clip(out, -32767, 32767).astype(np.int16)


def pack_block(D, base_b, p, ph, b):
    """The shipped arrays of one (program p, phase ph, base b) block from a bin's arrays D (the npz's keys)."""
    out = {f"X_{p}_{ph}_{b}": mm(D[f"X{ph}_{b}"]), f"F_{p}_{ph}_{b}": np.asarray(D[f"fell{ph}_{b}"], bool)}
    c = D[f"C{ph}_{b}"] if f"C{ph}_{b}" in D else np.r_[base_b["dl"], base_b["x"][0], base_b["n"]]
    out[f"C_{p}_{ph}_{b}"] = np.asarray(c, float)  # the grid's centre at this phase: waist correction, c_a, release ms
    if f"W{ph}_{b}" in D:  # the throw's genes at this phase
        out[f"W_{p}_{ph}_{b}"] = np.round(np.asarray(D[f"W{ph}_{b}"], float), 6)
    if f"GF{ph}_{b}" in D:  # the largest grip force up to the release: 0.1 N above 20 N, rounded up (255: none)
        gf = np.asarray(D[f"GF{ph}_{b}"], float)
        out[f"G_{p}_{ph}_{b}"] = np.where(np.isfinite(gf), np.clip(np.ceil((gf - 20.0) * 10.0), 0, 254),
                                          255).astype(np.uint8)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out[f"P_{p}_{ph}_{b}"] = mm(np.nanmean(np.asarray(D[f"P{ph}_{b}"], float), axis=2))  # the pelvis per (dl, ca)
    return out


def meta_base():
    return dict(rim_z=float(C.RIM_Z), dl_grid=list(DL_GRID), ca_grid=list(CA_GRID), nw=NW, jmax=JMAX, phases=PHASES,
                tick_s=0.1, settle_ticks=SETTLE_TICKS, place_s=float(bp.PLACE_S), programs=[])


def data_of(log, D):
    """{meta, a} for one bin as program 0 (the shipped format: builtin_players.walkin_best reads it)."""
    meta = meta_base()
    meta["programs"] = [dict(base=[dict(x=b["x"], dl=b["dl"], n=b["n"]) for b in log["base"]], cmds=log["prog"],
                             yc=log["yerr"], side=log["side"], **({"stance": log["stance"]} if log.get("stance") else {}))]
    a = {}
    for ph in range(PHASES):
        for b in range(len(log["base"])):
            if f"X{ph}_{b}" in D:
                a.update(pack_block(D, log["base"][b], 0, ph, b))
    return dict(meta=meta, a=a)


def pack(out, prefixes):
    """The WALKIN_B64 text of the bins `prefixes` (PREFIX.npz + PREFIX.json from `bin`), program i the i-th."""
    meta = meta_base()
    arrs = {}
    for p, name in enumerate(prefixes):
        D = dict(np.load(f"{name}.npz"))
        log = json.loads(Path(f"{name}.json").read_text())
        nb = len(log["base"])
        meta["programs"].append(dict(
            name=name, yc=log["yerr"], side=log["side"], half=log["half"], cmds=log["prog"],
            base=[dict(x=[round(v, 6) for v in b["x"]], dl=round(b["dl"], 6), n=int(b["n"])) for b in log["base"]],
            end=[np.round(D[f"end{ph}"], 5).tolist() for ph in range(PHASES)], path=np.round(D["path0"], 3).tolist(),
            val_ok=log.get("val_ok"), design=log.get("design"),
            **({"stance": log["stance"]} if log.get("stance") else {})))
        for ph in range(PHASES):
            for b in range(nb):
                arrs.update(pack_block(D, log["base"][b], p, ph, b))
    buf = io.BytesIO()
    np.savez_compressed(buf, meta=np.frombuffer(json.dumps(meta, separators=(",", ":")).encode(), dtype=np.uint8),
                        **arrs)
    b64 = base64.b64encode(buf.getvalue()).decode()
    Path(out).write_text(b64)
    print("packed", len(prefixes), "programs,", len(b64), "chars")


# ------------------------------------------------------------------------------------------------ one bin
def build_bin(pre, yc, side, half=0.025, d_end=D_END, full_all=True, full_s=FULL_S, n_val=16, design_it=None,
              robust=0):
    t0 = time.time()
    prog, dinfo = design_to(yc, side, D_end=d_end, verbose=True, only=design_it, robust=robust)
    log = dict(yerr=yc, side=side, half=half, prog=prog, design=dinfo, d_end=d_end, full_all=full_all, full_s=full_s)
    w, st0, path = replay(prog, yc, 0)
    log["end0"] = end_delta(st0, state(w))
    print("design", dinfo, "cmds", len(prog), round(time.time() - t0, 1), flush=True)
    plans, dt = Planner(w, budget_s=240.0, p_stop=0.999).plan(n_screen=40, n_refine=10)
    good = [o for o in plans if o["P"] >= 0.95] or plans[:4]
    good.sort(key=lambda o: (abs(o["dl"]) > 0.15, -round(o["P"], 2), abs(o["dl"])))
    seen, base, rejected = set(), [], []
    for o in good:  # a full rollout at phase 0: a basket, no fall within 3 s, no slip
        key = tuple(np.round(o["e"]["x"], 6))
        if key in seen:
            continue
        seen.add(key)
        fc = full_check(w, o["x"], o["dl"], o["n"], js=(0,), noise=NOISE_DRAWS)
        if any(not f["basket"] or f["fell"] or f["slipped"] for f in fc):  # (low-12: every noise draw too)
            rejected.append(dict(P=o["P"], dl=o["dl"], fc=fc))
            continue
        base.append(o)
        if len(base) >= 2 or len(seen) >= 6:
            break
    print("planner %.0f s" % dt, [(round(o["P"], 3), round(o["dl"], 3), round(o["ca"], 3), o["n"]) for o in base],
          "rejected", [(round(r["P"], 3), round(r["dl"], 3)) for r in rejected], flush=True)
    log["rejected"] = rejected
    log["base"] = [dict(x=[float(v) for v in o["x"]], dl=float(o["dl"]), n=int(o["n"]), P=float(o["P"]), D=o["e"]["D"],
                        B=o["e"]["B"], ca=o["ca"]) for o in base]
    data, log["full"], log["replanned"] = {}, {}, {}

    def store(ph, b, o, wph):
        arr, q = build_grid(wph, ph, o, full_all, full_s, log["full"], f"{ph}_{b}")
        for k, v in arr.items():
            data[f"{k}{ph}_{b}"] = v
        print("phase", ph, "base", b, "valid %.2f" % np.isfinite(arr["X"][..., 0]).mean(), "fell",
              int(arr["fell"].sum()), "centre q %.2f" % q, round(time.time() - t0, 1), flush=True)
        return q

    for ph in range(PHASES):
        wph, st0p, pathp = (w, st0, path) if ph == 0 else replay(prog, yc, ph)
        data[f"end{ph}"] = np.array(end_delta(st0p, state(wph)))
        data[f"path{ph}"] = np.array(pathp)
        poor = []
        for b, o in enumerate(base):
            if ph == 0:
                cx, cdl, cn = np.array(o["x"], float), float(o["dl"]), int(o["n"])
            else:  # this phase's stance differs (up to 0.5 m at the ring): the grid's centre re-solved for it
                rc = recenter(wph, o["x"], o["dl"], o["n"])
                cx, cdl, cn = (np.array(o["x"], float), float(o["dl"]), int(o["n"])) if rc is None else rc[:3]
                if rc is None or float(np.abs(rc[3]).max()) > 0.08:
                    poor.append(b)
                    continue
            q = store(ph, b, dict(x=cx, dl=cdl, n=cn), wph)
            if ph > 0 and q < 0.6:
                poor.append(b)
        if poor:  # this phase's stance needs its own throws: the planner on it, verified as at phase 0
            plans_p, dtp = Planner(wph, budget_s=150.0, p_stop=0.999).plan(n_screen=30, n_refine=6)
            goodp = [o for o in plans_p if o["P"] >= 0.9] or plans_p[:3]
            goodp.sort(key=lambda o: (abs(o["dl"]) > 0.15, -round(o["P"], 2), abs(o["dl"])))
            used, repl = set(), []
            for o in goodp:
                key = tuple(np.round(o["x"], 6))
                if key in used:
                    continue
                used.add(key)
                fc = full_check(wph, o["x"], o["dl"], o["n"], js=(0,), extra_s=full_s, noise=NOISE_DRAWS)
                if all(f["basket"] and not f["fell"] and not f["slipped"] for f in fc):
                    repl.append(o)
                if len(repl) >= len(poor) or len(used) >= 5:
                    break
            log["replanned"][str(ph)] = dict(poor=poor, planner_s=round(dtp, 1),
                                             found=[(round(o["P"], 3), round(o["dl"], 3)) for o in repl])
            print("  replanned phase", ph, "poor", poor, "found", log["replanned"][str(ph)]["found"], flush=True)
            for b, o in zip(poor, repl):
                store(ph, b, dict(x=np.array(o["x"], float), dl=float(o["dl"]), n=int(o["n"])), wph)
            for b in poor[len(repl):]:  # nothing found: this base has no data at this phase (all invalid)
                if f"X{ph}_{b}" not in data:
                    shp = (len(DL_GRID), len(CA_GRID), 2 * NW + 1)
                    data[f"X{ph}_{b}"] = np.full(shp + (2,), np.nan, np.float32)
                    data[f"P{ph}_{b}"] = np.full(shp + (2,), np.nan, np.float32)
                    data[f"GF{ph}_{b}"] = np.full(shp, np.nan, np.float32)
                    data[f"fell{ph}_{b}"] = np.ones(shp[:2], bool)
                    data[f"C{ph}_{b}"] = np.r_[base[b]["dl"], base[b]["x"][0], base[b]["n"]]
                    data[f"W{ph}_{b}"] = np.asarray(base[b]["x"], float)
    np.savez_compressed(pre + ".npz", **data)
    if STANCE_K:
        log["stance"] = stance_model(prog, yc, side, half, data_of(log, data), log=log)
    log["val"] = validate(prog, yc, half, log, data, n_val)
    log["val_ok"] = sum(1 for r in log["val"] if r.get("ok"))
    Path(pre + ".json").write_text(json.dumps(log))
    print("done", yc, side, "val ok", log["val_ok"], "/", len(log["val"]), round(time.time() - t0, 1), flush=True)


def validate(prog, yc, half, log, data, n=16):
    """Placements in the bin (the hand's jitter seeded): the program replayed, the throw planned by the shipped code
    (builtin_players.walkin_best on these data, as Reference.walk_in_shot does) and rolled out."""
    rows = []
    rng = np.random.default_rng(int(abs(yc) * 1000) + (7 if log["side"] > 0 else 3))
    dd = data_of(log, data)
    for it in range(n):
        yerr = float(rng.uniform(yc - half, yc + half))
        r0 = float(rng.uniform(8.4, 8.6))
        ang = float(rng.uniform(-0.6, 0.6))
        ph = int(rng.integers(0, PHASES))
        wv = placed(yerr, r0, ang, seed=1 if not VAL_NOISE else 1000 + it)  # (low-12: each its own noise)
        gr = np.random.default_rng([int(abs(yc) * 1000), it, 77])
        wv.hand_rng = {"A": gr, "B": gr}
        wv, _, _ = replay(prog, yerr, ph, r0, ang, w=wv)
        if wv is None:
            rows.append(dict(it=it, fail="fell_walk"))
            continue
        stv = state(wv)
        shift, sd = bp.walkin_stance(dd, 0, ph, stv)  # low-12: the stance model (as walkin_plan)
        best = bp.walkin_best(dd, 0, ph, bp.walkin_ring(stv, SPEC), bp._pel_check(stv, SPEC), shift=shift, sd=sd)
        if best is None or best[0] <= 0:
            rows.append(dict(it=it, fail="no_plan"))
            continue
        P, b, ddl, dca, dn, _ = best
        cdl, cca, cn = dd["a"][f"C_0_{ph}_{b}"]
        cn = int(round(cn))
        wk = f"W_0_{ph}_{b}"
        x = np.array(dd["a"][wk] if wk in dd["a"] else log["base"][b]["x"], float)
        x[0] = float(np.clip(cca + dca, 0.0, 1.0))
        q_start = np.array(stv["joints"]["target"], float)
        q_start[:12] = np.array(stv["joints"]["q"], float)[:12]
        th = bp.Throw(x, waist_yaw=cdl + ddl)
        t_cmd = wv.t()
        send(wv, th.command(q_start, SPEC, int(cn + dn), GRAV))
        handed = False
        while wv.t() < t_cmd + th.t_rec + 3.0 and not (wv.stopped or wv.done):
            wv.advance()
            if not handed and wv.t() >= t_cmd + th.t_rec + bp.HANDOVER_S - 1e-9:
                if wv.fallen["A1"] is None:
                    send(wv, {"type": "walk", "v": [0.0, 0.0, 0.0]})
                handed = True
        rel = next((e for e in wv.events if e["ev"] == "release"), None)
        fall_t = next((e["t"] for e in wv.events if e["ev"] == "fall"), None)
        made = any(e["ev"] == "basket" for e in wv.events)
        fell1 = fall_t is not None and fall_t <= t_cmd + th.t_end + 1.0
        ok = made and bool(rel and rel["two_point"] and not rel["slipped"]) and not fell1
        rows.append(dict(it=it, yerr=round(yerr, 4), r0=round(r0, 3), ph=ph, P=round(P, 3), b=b, ddl=round(ddl, 4),
                         dca=round(dca, 4), dn=dn, made=made, ok=ok, slipped=bool(rel and rel["slipped"]),
                         shift=np.round(shift[b], 3).tolist(),
                         fall=None if fall_t is None else round(fall_t - t_cmd - th.t_end, 2),
                         r_rel=None if rel is None else round(math.hypot(*rel["at"]), 3)))
        print("val", json.dumps(rows[-1]), flush=True)
    return rows


def restance(src, dst, n_val=16):
    """low-12: a bin built without a stance model (src: PREFIX.json + PREFIX.npz) -> the same grids with the stance
    model fitted (STANCE_K walks) and the validation re-run with it (n_val placements) -> dst.json + dst.npz."""
    t0 = time.time()
    log = json.loads(Path(src + ".json").read_text())
    data = dict(np.load(src + ".npz"))
    log["val_before_stance"] = dict(ok=log.get("val_ok"), n=len(log.get("val") or []))
    log["stance"] = stance_model(log["prog"], log["yerr"], log["side"], log["half"], data_of(log, data), log=log)
    log["val"] = validate(log["prog"], log["yerr"], log["half"], log, data, n_val)
    log["val_ok"] = sum(1 for r in log["val"] if r.get("ok"))
    np.savez_compressed(dst + ".npz", **data)
    Path(dst + ".json").write_text(json.dumps(log))
    print("done", log["yerr"], log["side"], "val ok", log["val_ok"], "/", len(log["val"]), round(time.time() - t0, 1),
          flush=True)


# ------------------------------------------------------------------------------------------------ the checks
def check(P, PH, bases=None, full_all=True, full_s=FULL_S):
    """Re-derive the embedded block (program P, phase PH) from the embedded program and centres; compare."""
    t0, c0 = time.time(), time.process_time()
    d = bp.walkin_data(C.RIM_Z)
    meta, a = d["meta"], d["a"]
    for k, v in (("dl_grid", list(DL_GRID)), ("ca_grid", list(CA_GRID)), ("nw", NW), ("settle_ticks", SETTLE_TICKS),
                 ("phases", PHASES), ("jmax", JMAX)):
        assert meta[k] == v, (k, meta[k], v)
    pr = meta["programs"][P]
    out = dict(program=P, name=pr["name"], yc=pr["yc"], side=pr["side"], phase=PH)
    wph, st0, path = replay(pr["cmds"], pr["yc"], PH)
    if wph is None:
        out["error"] = "the program fell"
        return out
    end = np.round(end_delta(st0, state(wph)), 5)
    out["end"] = dict(rebuilt=end.tolist(), embedded=pr["end"][PH],
                      max_abs=float(np.abs(end - np.array(pr["end"][PH])).max()))
    if PH == 0:
        pth = np.round(np.array(path), 3)
        emb = np.array(pr["path"])
        out["path"] = dict(same_shape=pth.shape == emb.shape,
                           max_abs=float(np.abs(pth - emb).max()) if pth.shape == emb.shape else None)
    out["blocks"] = {}
    for b in (range(len(pr["base"])) if bases is None else bases):
        c = np.asarray(a[f"C_{P}_{PH}_{b}"], float)
        wk = f"W_{P}_{PH}_{b}"
        x = np.array(a[wk] if wk in a else pr["base"][b]["x"], float)
        x[0] = float(c[1])  # (W's own c_a is the centre's; a v2 block without W: the base's genes, the centre's c_a)
        arr, q = build_grid(wph, PH, dict(x=x, dl=float(c[0]), n=int(round(c[2]))), full_all, full_s)
        D = {f"{k}{PH}_{b}": v for k, v in arr.items()}
        if wk not in a:
            D.pop(f"W{PH}_{b}")
        new = pack_block(D, pr["base"][b], P, PH, b)
        rep = {}
        for key in sorted(set(new) | {f"{k}_{P}_{PH}_{b}" for k in "XFPGCW" if f"{k}_{P}_{PH}_{b}" in a}):
            if key not in new or key not in a:
                rep[key[0]] = "only rebuilt" if key in new else "only embedded"
                continue
            A, B = np.asarray(new[key]), np.asarray(a[key])
            if A.shape != B.shape:
                rep[key[0]] = dict(shape=(A.shape, B.shape))
                continue
            diff = A.astype(float) != B.astype(float)
            r = dict(cells=int(A.size), differ=int(diff.sum()))
            if key[0] in "XPG" and diff.any():
                fin = (A.astype(float) != (-32768 if key[0] != "G" else 255)) & \
                      (B.astype(float) != (-32768 if key[0] != "G" else 255))
                r["valid_mismatch"] = int((diff & ~fin).sum())  # valid in one, none in the other
                both = diff & fin
                r["max_abs"] = float(np.abs(A.astype(float) - B.astype(float))[both].max()) if both.any() else 0.0
            if key[0] == "F" and diff.any():
                r["rebuilt"], r["embedded"] = A.astype(int).tolist(), B.astype(int).tolist()
            rep[key[0]] = r
        rep["exact"] = all(isinstance(v, dict) and v.get("differ") == 0 for k, v in rep.items() if k != "exact")
        rep["centre_q"] = round(q, 3)
        out["blocks"][b] = rep
        print(json.dumps({b: rep}), flush=True)
    out["wall_s"], out["cpu_s"] = round(time.time() - t0, 1), round(time.process_time() - c0, 1)
    return out


def check_design(yc, side, d_end=D_END):
    t0, c0 = time.time(), time.process_time()
    d = bp.walkin_data(C.RIM_Z)
    pr = next((p for p in d["meta"]["programs"] if abs(p["yc"] - yc) < 1e-9 and p["side"] == side), None)
    prog, info = design_to(yc, side, D_end=d_end, verbose=True)
    out = dict(yc=yc, side=side, d_end=d_end, design=info, cmds=len(prog))
    if pr is None:
        out["embedded"] = None
    else:
        emb = pr["cmds"]
        same = emb == prog
        first = next((i for i, (u, v) in enumerate(zip(emb, prog)) if u != v), None)
        out.update(embedded_design=pr.get("design"), embedded_cmds=len(emb), identical=same,
                   first_difference=None if same else (first if first is not None else min(len(emb), len(prog))))
    out["wall_s"], out["cpu_s"] = round(time.time() - t0, 1), round(time.process_time() - c0, 1)
    return out


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    a = argv[1:]
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d  # noqa: E731
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    full_all = opt("--full", "all") == "all"
    global NOISE_DRAWS, VAL_NOISE
    NOISE_DRAWS = min(opt("--noise-draws", 0), len(NOISE_SEEDS))  # low-12: the robustness checks' extra noise draws
    VAL_NOISE = bool(opt("--val-noise", 0))  # low-12: the validation placements each in a world of its own seed
    global STANCE_K
    STANCE_K = opt("--stance-k", STANCE_K)  # low-12: the stance model's training walks (0: none)
    if argv[0] == "bin":
        build_bin(pos[0], float(pos[1]), float(pos[2]), opt("--half", 0.025), opt("--d-end", D_END), full_all,
                  opt("--full-s", FULL_S), n_val=opt("--val-n", 16),
                  design_it=opt("--design-it", -1) if "--design-it" in a else None,
                  robust=opt("--robust-design", 0))
        return 0
    if argv[0] == "stance":
        restance(pos[0], pos[1], opt("--val-n", 16))
        return 0
    if argv[0] == "pack":
        pack(pos[0], pos[1:])
        return 0
    if argv[0] == "check":
        bases = [int(pos[2])] if len(pos) > 2 else None
        out = check(int(pos[0]), int(pos[1]), bases, full_all, opt("--full-s", FULL_S))
        print(json.dumps(out))
        return 0 if all(r.get("exact") for r in out.get("blocks", {}).values()) and out["end"]["max_abs"] == 0 else 1
    if argv[0] == "design":
        out = check_design(float(pos[0]), float(pos[1]), opt("--d-end", D_END))
        print(json.dumps(out))
        return 0 if out.get("identical") else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
