"""Sim-to-sim validation of the runner in the match's own stack: one G1 mounted as beach volleyball mounts it
(robot.py: palms, self-collision pairs, contact bits) on flat ground, MuJoCo 3.3.7, 1 ms implicitfast steps, driven
by the robot library's Arbiter (bodies/control/arbiter.py: the legs' PD at 1 kHz, every motor through Unitree's
torque-speed curve and the URDF effort; the waist and arms on the body's servo and the arbiter's plans).

    python sports/beachvolleyball/runner/validate.py --jobs 8 --out /tmp/runner_val.json
    (options: --weights runner_g1.npz, --walker falcon_legs for the FALCON baseline, --quick, --back 2.5: the
     backward cap of every run and the BACK envelope's (default 1.5, the training range of v1);
     --legs 60: only the leg-leg contact study, 60 min of each command mix)

Measures (per run: a command profile, the arms at rest or moved at random with 5 N s palm impulses):
  track    steady speed per command (mean over the last 3 s of 8 s, heading frame) and falls
  step     0 -> v (command step, and ramps at 2 and 4 m/s^2): time to 90 % of the steady speed; v -> 0: time to
           |v| < 0.1 m/s and the stopping distance
  turn     yaw rate per command, in place and running
  robust   20 s episodes: a random command every 0.5-3 s inside an envelope (SAFE, CONTROL), random arm plans at up
           to the joint speed limits, a 5 N s impulse at a palm every 1-3 s; falls (pelvis below 0.45 m)
  motors   over every run: the share of 1 ms steps with a leg torque cut by the torque-speed curve / effort (any leg
           joint, and per joint), leg joint speeds over the URDF limit, the peak speed ratio; foot slip (the speed of
           foot spheres touching the ground); self-collision events (legs, arms)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
ROOT = SPORT.parents[1]
for p in (str(HERE), str(SPORT), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402

import robot as RB  # noqa: E402
from bodies.control.arbiter import Arbiter  # noqa: E402
from runner.runner import Runner, install  # noqa: E402  (the package: SPORT is before HERE)

SCENE = """<mujoco model="g1_runner_check">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.001" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="200 200 0.1" contype="15" conaffinity="15"/>
  </worldbody>
</mujoco>"""
SUB, DT = 10, 0.01
TRAIN_CAP = (3.5, 1.5, 1.2, 2.5)                       # forward, backward, sideways, turn (the training range)
SAFE = dict(fwd=2.0, back=0.8, side=0.5, turn=1.57)     # the coordinator's envelopes (2026-10-21)
CONTROL = dict(fwd=3.0, back=1.0, side=1.0, turn=1.57)
V2 = dict(fwd=3.0, back=1.2, side=1.0, turn=1.57)         # the runner v2's targets (2026-10-23)
MATCH = dict(fwd=3.0, back=1.0, side=1.0, turn=2.5)      # the match's CAP (runner.py): the yaw feed-forward needs 2.5
ENVELOPES = {"safe": SAFE, "control": CONTROL, "v2": V2, "match": MATCH}


def envelope(name):
    """ENVELOPES[name]; "back": CONTROL with the backward cap of the runs (--back, phase 6's faster backwards)."""
    return dict(CONTROL, back=TRAIN_CAP[1]) if name == "back" else ENVELOPES[name]
LEG_SPEED = None                                        # filled from body.toml at Sim()

UB_RANGE = {"waist_yaw_joint": (-0.8, 0.8), "waist_roll_joint": (-0.25, 0.25), "waist_pitch_joint": (-0.3, 0.45)}
for _s, _g in (("left", 1.0), ("right", -1.0)):
    UB_RANGE.update({f"{_s}_shoulder_pitch_joint": (-3.0, 1.2),
                     f"{_s}_shoulder_roll_joint": tuple(sorted((_g * -0.2, _g * 2.0))),
                     f"{_s}_shoulder_yaw_joint": (-1.4, 1.4), f"{_s}_elbow_joint": (-0.9, 2.0),
                     f"{_s}_wrist_roll_joint": (-1.5, 1.5), f"{_s}_wrist_pitch_joint": (-1.2, 1.2),
                     f"{_s}_wrist_yaw_joint": (-1.2, 1.2)})


class Sim:
    def __init__(self, walker="runner", weights=None, cap=None, accel=(20.0, 20.0, 40.0), seed=0):
        root = ET.fromstring(SCENE)
        RB.mount(root, 0, (0.85, 0.25, 0.2, 1.0))
        self.m = m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        RB.contact_bits(m, 1)
        self.d = d = mujoco.MjData(m)
        self.rig = rig = RB.B.rig(m, RB.prefix(0), hand=None, walker="falcon_legs")
        self.arb = arb = Arbiter(rig)
        self.walker = walker
        if walker == "runner":
            self.pol = Runner(weights) if weights else Runner()
            install(arb, self.pol, cap=cap or TRAIN_CAP, accel=accel)
        else:                                                # FALCON: its joystick caps, the given rate limit
            self.pol = None
            arb.cmd_step = np.asarray(accel, float) * arb.dt
        rig.place(d, rig.rest, pos=(0.0, 0.0, RB.STAND_Z), yaw=0.0)
        d.qpos[arb.qadr[15:29]] = RB.ARM_REST
        arb.reset(d)
        mujoco.mj_forward(m, d)
        self.rng = np.random.default_rng(seed)
        L = RB.B.decl["limits"]["leg"]["speed_rad_s"]
        self.leg_speed = np.array(L * 2, float)
        self.pelvis = rig.base_body
        self.palms = [m.body(RB.prefix(0) + f"{s}_wrist_yaw_link").id for s in ("left", "right")]
        self.palm_site = [m.site(RB.prefix(0) + f"{s}_palm").id for s in ("left", "right")]
        self.foot_geoms = {g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
                           and m.body(m.geom_bodyid[g]).name.endswith("ankle_roll_link")}
        self.floor = m.geom("floor").id
        names = [n.replace(RB.prefix(0), "") for n in (m.joint(int(m.dof_jntid[v])).name for v in arb.vadr)]
        self.ub_lo = np.array([UB_RANGE[n][0] for n in names[12:]])
        self.ub_hi = np.array([UB_RANGE[n][1] for n in names[12:]])
        # motor statistics: wrap the arbiter's output stage (requested vs applied torque)
        self.n_ms = 0
        self.clip_any = 0
        self.clip_joint = np.zeros(12)
        self.over_speed = 0
        self.peak_ratio = 0.0
        self.peak_tau_ratio = np.zeros(12)
        self.slip = []
        self.pw = np.zeros((1000, 2))                        # the last 1 s of positive mechanical power (legs, all)
        self.pw_sum10, self.pw_sum1s = np.zeros(2), np.zeros(2)
        self.pw_peak10, self.pw_peak1s = np.zeros(2), np.zeros(2)
        orig = arb.act.write

        def write(dd, tau, kd=None, _orig=orig):        # kd: the damping (implicit PD, bodies/servo.py Actuators)
            t = _orig(dd, tau) if kd is None else _orig(dd, tau, kd)
            req, out = np.asarray(tau)[:12], t[:12]
            cut = np.abs(out) < np.abs(req) - 1e-9
            self.clip_any += bool(cut.any())
            self.clip_joint += cut
            return t
        arb.act.write = write
        self.tau_max = arb.tau_max[:12]
        self.impulse = None                                  # (steps left, body, force, point)
        self.next_impulse = math.inf
        self.ub_plan_until = math.inf
        self.t = 0.0
        self.log = []
        self.on_ms = None                                    # a callback after every 1 ms step (run_legs)

    # --- disturbances
    def arms_random(self, on=True):
        self.ub_plan_until = 0.0 if on else math.inf

    def impulses(self, on=True):
        self.next_impulse = self.t + self.rng.uniform(1.0, 3.0) if on else math.inf

    def _new_arm_plan(self):
        arb, rng = self.arb, self.rng
        q = arb.q_b[12:].copy()
        speed = arb.speed[12:] * 0.95
        rows, n = [], int(rng.integers(50, 200))
        goal = None
        hold = 0
        for _ in range(n):
            if hold <= 0:
                rest = rng.random() < 0.25
                goal = arb.rest[12:].copy() if rest else rng.uniform(self.ub_lo, self.ub_hi)
                frac = 1.0 if rng.random() < 0.3 else rng.uniform(0.05, 0.6)     # sudden (at the limits) or slower
                v = speed * frac
                hold = int(rng.integers(25, 150))
            q = q + np.clip(goal - q, -v * DT, v * DT)
            rows.append(q.copy())
            hold -= 1
        why = arb.plan(self.d, ["waist", "arms"], np.array(rows))
        if why is not None:
            raise RuntimeError(f"arm plan refused: {why}")
        return n * DT

    def _impulse_start(self):
        side = int(self.rng.integers(2))
        u = self.rng.normal(size=3)
        u /= np.linalg.norm(u)
        dur = 2                                              # ms: 5 N s as 2500 N for 2 ms
        self.impulse = [dur, self.palms[side], u * 5.0 / (dur * 1e-3), self.palm_site[side]]
        self.next_impulse = self.t + self.rng.uniform(1.0, 3.0)

    # --- stepping
    def walk(self, cmd):
        self.arb.walk(self.d, cmd)

    def step(self):
        m, d, arb = self.m, self.d, self.arb
        if self.t >= self.ub_plan_until:
            self.ub_plan_until = self.t + self._new_arm_plan()
        if self.t >= self.next_impulse:
            self._impulse_start()
        arb.begin_step(d)
        for sub in range(1, SUB + 1):
            d.qfrc_applied[:] = 0.0
            if self.impulse is not None:
                k, body, f, site = self.impulse
                mujoco.mj_applyFT(m, d, f, np.zeros(3), d.site_xpos[site], body, d.qfrc_applied)
                self.impulse[0] -= 1
                if self.impulse[0] <= 0:
                    self.impulse = None
            arb.apply(d, sub)
            mujoco.mj_step(m, d)
            self.rig.selfcol.update(d)
            self._motor_stats()
            if self.on_ms is not None:
                self.on_ms()
        self.t += DT
        p = d.xpos[self.pelvis]
        R = d.xmat[self.pelvis].reshape(3, 3)
        yaw = math.atan2(R[1, 0], R[0, 0])
        v = d.qvel[self.rig.fvadr:self.rig.fvadr + 3]
        c, s = math.cos(yaw), math.sin(yaw)
        vh = (c * v[0] + s * v[1], -s * v[0] + c * v[1])
        wz = float((R @ d.qvel[self.rig.fvadr + 3:self.rig.fvadr + 6])[2])
        self.log.append((self.t, p[0], p[1], p[2], yaw, vh[0], vh[1], wz))
        return p[2] < RB.FALL_Z

    def _motor_stats(self):
        d, arb = self.d, self.arb
        qd = d.qvel[arb.vadr[:12]]
        self.n_ms += 1
        r = np.abs(qd) / self.leg_speed
        self.over_speed += bool((r > 1.0).any())
        self.peak_ratio = max(self.peak_ratio, float(r.max()))
        f = d.actuator_force[arb.aid]                        # the applied torque (with implicit PD damping ctrl
        self.peak_tau_ratio = np.maximum(self.peak_tau_ratio, np.abs(f[:12]) / self.tau_max)   # is tau + kd qd)
        p = np.maximum(f * d.qvel[arb.vadr], 0.0)                         # W per motor (gear 1)
        P = np.array([p[:12].sum(), p.sum()])
        i = self.n_ms % 1000
        self.pw_sum10 += P - self.pw[(i - 10) % 1000]
        self.pw_sum1s += P - self.pw[i]
        self.pw[i] = P
        self.pw_peak10 = np.maximum(self.pw_peak10, self.pw_sum10 / 10.0)
        if self.n_ms >= 1000:
            self.pw_peak1s = np.maximum(self.pw_peak1s, self.pw_sum1s / 1000.0)
        if self.n_ms % 5 == 0:                               # foot slip, sampled every 5 ms
            for i in range(d.ncon):
                c = d.contact[i]
                g = c.geom1 if c.geom1 in self.foot_geoms else c.geom2 if c.geom2 in self.foot_geoms else -1
                if g < 0 or self.floor not in (c.geom1, c.geom2):
                    continue
                vel = np.zeros(6)
                mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_GEOM, g, vel, 0)
                self.slip.append(float(np.hypot(vel[3], vel[4])))

    def run(self, seconds, cmd_fn):
        """Step for `seconds` with cmd_fn(t) -> command (or None to keep); returns the fall time or None."""
        for _ in range(int(round(seconds / DT))):
            c = cmd_fn(self.t)
            if c is not None:
                self.walk(c)
            if self.step():
                return self.t
        return None

    def stats(self):
        sc = self.rig.self_collisions()
        mon = self.rig.selfcol
        leg = ("hip", "knee", "ankle")
        legs = [v for k, v in mon.by_pair.items() if all(any(w in g for w in leg) for g in mon.names[k])]
        return {"selfcol_legs": sum(v[0] for v in legs), "selfcol_legs_peak_n": max([v[1] for v in legs] or [0.0]),
                "ms": self.n_ms, "clip_any": self.clip_any, "clip_joint": self.clip_joint.tolist(),
                "over_speed": self.over_speed, "peak_speed_ratio": self.peak_ratio,
                "peak_tau_ratio": self.peak_tau_ratio.tolist(), "slip": self.slip,
                "selfcol_events": sc.get("events", 0), "selfcol_worst": sc.get("worst", sc.get("pairs_top", None)),
                "power_peak10_w": self.pw_peak10.tolist(), "power_peak1s_w": self.pw_peak1s.tolist()}


def _arr(log):
    return np.array(log)


def smooth(x, n=20):
    k = np.ones(n) / n
    return np.convolve(x, k, mode="same")


# ------------------------------------------------------------------------------------------- the runs
def run_track(args):
    cmd, disturbed, walker, weights, seed = args
    s = Sim(walker, weights, seed=seed, accel=(4.0, 4.0, 8.0))
    if disturbed:
        s.arms_random()
        s.impulses()
    fell = s.run(8.0, lambda t: cmd if t < DT else None)
    L = _arr(s.log)
    tail = L[L[:, 0] > 5.0]
    out = {"kind": "track", "cmd": list(cmd), "disturbed": disturbed, "fell": fell}
    if fell is None:
        out.update(vx=float(tail[:, 5].mean()), vy=float(tail[:, 6].mean()), wz=float(tail[:, 7].mean()),
                   vx_std=float(tail[:, 5].std()))
    out["stats"] = s.stats()
    return out


def run_step(args):
    """A command step from standing (rate-limited by the arbiter at `accel`), held T_on, then 0. Speeds along the
    command's direction (heading frame; yaw rate for a turn)."""
    cmd, accel, disturbed, walker, weights, seed = args
    cmd = np.asarray(cmd, float)
    s = Sim(walker, weights, seed=seed, accel=(accel, accel, 2 * accel))
    if disturbed:
        s.arms_random()
        s.impulses()
    T_on = 5.0
    fell = s.run(T_on + 4.0, lambda t: cmd if t < T_on else np.zeros(3))
    L = _arr(s.log)
    out = {"kind": "step", "cmd": cmd.tolist(), "accel": accel, "disturbed": disturbed, "fell": fell}
    if fell is None:
        t = L[:, 0]
        if np.any(cmd[:2]):
            u = cmd[:2] / np.linalg.norm(cmd[:2])
            v = L[:, 5] * u[0] + L[:, 6] * u[1]
            speed = np.hypot(L[:, 5], L[:, 6])
        else:
            v = L[:, 7] * np.sign(cmd[2])
            speed = np.abs(L[:, 7])
        vs = smooth(v, 10)
        steady = float(v[(t > T_on - 2.0) & (t <= T_on)].mean())
        f = lambda m: float(t[np.nonzero(m)[0][0]]) if np.any(m) else None
        on = t <= T_on
        t10, t90 = f(on & (vs >= 0.1 * steady)), f(on & (vs >= 0.9 * steady))
        i1 = np.searchsorted(t, 1.0)
        d1 = float(np.hypot(L[i1, 1] - L[0, 1], L[i1, 2] - L[0, 2])) if np.any(cmd[:2]) else None
        vss = smooth(speed, 10)
        stop = np.nonzero((t > T_on) & (vss < (0.1 if np.any(cmd[:2]) else 0.15)))[0]
        t_stop = float(t[stop[0]] - T_on) if len(stop) else None
        i0 = np.searchsorted(t, T_on)
        dist = float(np.hypot(L[stop[0], 1] - L[i0, 1], L[stop[0], 2] - L[i0, 2])) if len(stop) else None
        end = float(np.hypot(L[-1, 1] - L[i0, 1], L[-1, 2] - L[i0, 2]))
        out.update(steady=steady, t10=t10, t90=t90, dist_1s=d1, t_stop=t_stop, stop_dist=dist, end_dist=end)
    out["stats"] = s.stats()
    return out


def run_dash(args):
    """A dash to a goal with the match's navigator (navigate.py Navigator, hold_face: facing +x all the way, as a
    receiver facing the net), from standing: the time until it is there (within 5 cm, speed < 0.1 m/s), the
    overshoot past the goal, the drift over 2 s standing there."""
    dist, ang, disturbed, walker, weights, walking, seed = args
    import navigate as NV
    s = Sim(walker, weights, seed=seed, accel=(walking["accel_m_s2"],) * 2 + (2 * walking["accel_m_s2"],))
    if disturbed:
        s.arms_random()
        s.impulses()
    goal = np.array([dist * math.cos(ang), dist * math.sin(ang)])
    nav = NV.Navigator(walking, goal[0], goal[1], face=0.0, hold_face=True, lag=walking["lag"])
    d, rig, arb = s.d, s.rig, s.arb
    arrive, over, fell, t_there, within = None, 0.0, None, None, {}
    u = goal / np.linalg.norm(goal)
    for _ in range(int(8.0 / DT)):
        p = d.xpos[s.pelvis]
        v = d.qvel[rig.fvadr:rig.fvadr + 2]
        R = d.xmat[s.pelvis].reshape(3, 3)
        st = {"x": p[0], "y": p[1], "yaw": math.atan2(R[1, 0], R[0, 0]), "vx": v[0], "vy": v[1], "walk": arb.cmd}
        s.walk(nav.step(st))
        if s.step():
            fell = s.t
            break
        p = d.xpos[s.pelvis]
        over = max(over, float((p[:2] - goal) @ u))
        e = float(np.linalg.norm(p[:2] - goal))
        for r_ in (0.2, 0.1):
            if e < r_ and within.get(r_) is None:
                within[r_] = s.t
        near = np.linalg.norm(p[:2] - goal) < 0.05 and np.hypot(*d.qvel[rig.fvadr:rig.fvadr + 2]) < 0.1
        if near and arrive is None:
            arrive, t_there = s.t, p[:2].copy()
        if arrive is not None and s.t > arrive + 2.0:
            break
    out = {"kind": "dash", "dist": dist, "ang_deg": round(math.degrees(ang)), "disturbed": disturbed, "fell": fell,
           "arrive_s": arrive, "overshoot_m": over, "t20cm": within.get(0.2), "t10cm": within.get(0.1)}
    if arrive is not None and fell is None:
        out["drift_2s_m"] = float(np.linalg.norm(d.xpos[s.pelvis][:2] - t_there))
    out["stats"] = s.stats()
    return out


MODES = ("stand", "forward", "back", "side", "mixed")


def height_floor(c) -> float:
    """The lowest height command the runner v2 trained with at the command c (runner.py height_floor)."""
    from runner.runner import height_floor as floor
    return floor(math.hypot(c[0], c[1]))


def command_mix(E, rng, pol=None):
    """A random command every 0.5-3 s inside the envelope E (the robust and leg-contact runs): (cmd_fn, state); with
    a runner that has a height input (pol), 40 % of the commands also crouch (a height down to the trained floor)."""
    state = {"next": 0.0, "mode": "stand", "cmd": np.zeros(3), "h": None}
    heights = pol is not None and pol.height is not None

    def cmd_fn(t):
        if t < state["next"]:
            return None
        state["next"] = t + rng.uniform(0.5, 3.0)
        mode = int(rng.integers(5))
        c = np.zeros(3)
        if mode == 1:
            c[0] = rng.uniform(0.0, E["fwd"])
            c[2] = rng.uniform(-0.5, 0.5) * E["turn"]
        elif mode == 2:
            c[0] = -rng.uniform(0.0, E["back"])
        elif mode == 3:
            c[1] = rng.uniform(-E["side"], E["side"])
            c[0] = rng.uniform(-0.3, 0.5)
        elif mode == 4:
            c[0] = rng.uniform(-E["back"], E["fwd"])
            c[1] = rng.uniform(-E["side"], E["side"])
            c[2] = rng.uniform(-E["turn"], E["turn"])
        state["mode"], state["cmd"] = MODES[mode], c
        if heights:
            top = pol.height_nominal if math.hypot(c[0], c[1]) > 2.0 else 0.80
            pol.set_height(rng.uniform(height_floor(c), top) if rng.random() < 0.4 else pol.height_nominal)
            state["h"] = pol.height
        return c
    return cmd_fn, state


def run_height(args):
    """The height command (runner v2): from standing at the nominal height, the height h and the command c at t = 0
    (a step; the height ramp of the policy itself), 6 s: the pelvis height and speed over the last 3 s, the time until
    the pelvis is within 3 cm of h."""
    h, c, disturbed, walker, weights, seed = args
    s = Sim(walker, weights, seed=seed, accel=(4.0, 4.0, 8.0))
    if disturbed:
        s.arms_random()
        s.impulses()
    s.pol.set_height(h)
    fell = s.run(6.0, lambda t: c if t < DT else None)
    L = _arr(s.log)
    out = {"kind": "height", "h": h, "cmd": list(c), "disturbed": disturbed, "fell": fell}
    if fell is None:
        tail = L[L[:, 0] > 3.0]
        near = np.nonzero(np.abs(L[:, 3] - h) < 0.03)[0]
        out.update(z=float(tail[:, 3].mean()), z_std=float(tail[:, 3].std()), vx=float(tail[:, 5].mean()),
                   vy=float(tail[:, 6].mean()), t_reach=float(L[near[0], 0]) if len(near) else None)
    out["stats"] = s.stats()
    return out


def run_robust(args):
    env, seed, walker, weights, seconds = args
    E = envelope(env)
    s = Sim(walker, weights, seed=seed, accel=(4.0, 4.0, 8.0))
    s.arms_random()
    s.impulses()
    cmd_fn, _ = command_mix(E, np.random.default_rng(1000 + seed), s.pol)
    fell = s.run(seconds, cmd_fn)
    return {"kind": "robust", "env": env, "seed": seed, "fell": fell, "stats": s.stats()}


def run_legs(args):
    """Leg-leg contacts in an episode of the robust mix (arms random, palm impulses): every contact between two leg
    geoms (the robot's self-collision pairs: left x right leg, shin x foot), merged into events (gaps < 5 ms), with
    the peak normal force (1 ms), the peak 10 ms mean, the command in force; after a fall the episode runs 1 s more."""
    env, seed, walker, weights, seconds = args
    E = envelope(env)
    s = Sim(walker, weights, seed=seed, accel=(4.0, 4.0, 8.0))
    s.arms_random()
    s.impulses()
    cmd_fn, state = command_mix(E, np.random.default_rng(5000 + seed), s.pol)
    m, d = s.m, s.d
    pre = RB.prefix(0)
    side = {}
    for g in range(m.ngeom):
        b = m.body(int(m.geom_bodyid[g])).name.replace(pre, "")
        if (m.geom_contype[g] or m.geom_conaffinity[g]) and any(k in b for k in ("hip", "knee", "ankle")):
            side[g] = b.split("_")[0]
    events, cur, f6 = [], None, np.zeros(6)

    def on_ms():
        nonlocal cur
        F, cross = 0.0, False
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 in side and c.geom2 in side:
                mujoco.mj_contactForce(m, d, i, f6)
                F += abs(f6[0])
                cross = cross or side[c.geom1] != side[c.geom2]
        if F > 0.0:
            if cur is None or cur["gap"] >= 5:
                if cur is not None:
                    events.append(cur)
                cur = {"t": float(s.t), "F": [], "gap": 0, "mode": state["mode"], "cmd": state["cmd"].tolist(),
                       "cross": False}
            cur["F"] += [0.0] * cur["gap"] + [F]
            cur["gap"] = 0
            cur["cross"] = cur["cross"] or cross
        elif cur is not None:
            cur["gap"] += 1
    s.on_ms = on_ms
    fall = None
    for _ in range(int(round(seconds / DT))):
        c = cmd_fn(s.t)
        if c is not None:
            s.walk(c)
        if s.step() and fall is None:
            fall = s.t
        if fall is not None and s.t >= fall + 1.0:
            break
    if cur is not None:
        events.append(cur)
    out = []
    for e in events:
        F = np.array(e["F"])
        k = min(10, len(F))
        m10 = float(np.convolve(F, np.ones(k) / 10.0, mode="valid").max())
        near_fall = fall is not None and e["t"] >= fall - 1.0
        out.append({"t": e["t"], "ms": len(F), "peak_n": float(F.max()), "peak10_n": m10, "mode": e["mode"],
                    "cmd": e["cmd"], "cross": e["cross"], "fall": bool(near_fall)})
    normal_s = (fall - 1.0) if fall is not None else s.t
    st = s.stats()
    return {"kind": "legs", "env": env, "seed": seed, "fell": fall, "sim_s": float(s.t), "normal_s": float(normal_s),
            "events": out, "monitor_legs": st["selfcol_legs"], "monitor_legs_peak_n": st["selfcol_legs_peak_n"]}


def run_stops(args):
    """Range stops and foot forces in an episode of the robust mix (arms random, palm impulses): per joint the 1 ms
    steps at a range stop (a joint-limit constraint of the solver), the stop events (entries) and their peak
    constraint torque (efc_force: the stop's, not the motor's); each foot's contact force (cfrc_ext after
    mj_rnePostConstraint) in body weights, the peak of every 10 ms; after a fall the episode runs 1 s more (events
    within 1 s of the fall are the fall's)."""
    env, seed, walker, weights, seconds = args
    s = Sim(walker, weights, seed=seed, accel=(4.0, 4.0, 8.0))
    s.arms_random()
    s.impulses()
    cmd_fn, state = command_mix(envelope(env), np.random.default_rng(7000 + seed), s.pol)
    m, d, arb = s.m, s.d, s.arb
    jidx = np.full(m.njnt, -1)
    for k, j in enumerate(arb.JOINTS):
        jidx[m.joint(RB.prefix(0) + j).id] = k
    LIMIT = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
    feet = [arb.foot_body["left"], arb.foot_body["right"]]
    bw = float(m.body_subtreemass[s.pelvis]) * 9.81
    prev = np.zeros(29, bool)
    cur_peak = np.zeros(29)
    cur_t = np.zeros(29)
    events, ms_in = [], np.zeros(29, int)
    foot10, buf = [], np.zeros(2)

    def on_ms():
        nonlocal prev, buf
        f = np.zeros(29)
        n = d.nefc
        if n:
            t = d.efc_type[:n]
            sel = t == LIMIT
            if sel.any():
                k = jidx[d.efc_id[:n][sel]]
                ok = k >= 0
                np.maximum.at(f, k[ok], np.abs(d.efc_force[:n][sel][ok]))
        now = f > 0.0
        ms_in[now] += 1
        start = now & ~prev
        cur_peak[start], cur_t[start] = 0.0, s.t
        cur_peak[now] = np.maximum(cur_peak[now], f[now])
        for j in np.nonzero(prev & ~now)[0]:
            events.append((float(cur_t[j]), int(j), float(cur_peak[j]), state["mode"]))
        prev = now
        mujoco.mj_rnePostConstraint(m, d)
        buf = np.maximum(buf, [np.linalg.norm(d.cfrc_ext[b, 3:]) / bw for b in feet])
        if s.n_ms % 10 == 0:
            foot10.append((float(s.t), float(buf[0]), float(buf[1])))
            buf = np.zeros(2)
    s.on_ms = on_ms
    fall = None
    for _ in range(int(round(seconds / DT))):
        c = cmd_fn(s.t)
        if c is not None:
            s.walk(c)
        if s.step() and fall is None:
            fall = s.t
        if fall is not None and s.t >= fall + 1.0:
            break
    for j in np.nonzero(prev)[0]:
        events.append((float(cur_t[j]), int(j), float(cur_peak[j]), state["mode"]))
    cut = (fall - 1.0) if fall is not None else math.inf
    F = np.array(foot10) if foot10 else np.zeros((1, 3))
    normal = F[F[:, 0] < cut]
    return {"kind": "stops", "env": env, "seed": seed, "fell": fall, "sim_s": float(s.t),
            "normal_s": float(min(cut, s.t)), "events": [e + (bool(e[0] >= cut),) for e in events],
            "ms_in_stop": ms_in.tolist(), "rated_nm": arb.tau_max.tolist(),
            "foot_peak_bw_normal": float(normal[:, 1:].max()) if len(normal) else 0.0,
            "foot_p999_bw_normal": float(np.percentile(normal[:, 1:], 99.9)) if len(normal) else 0.0,
            "foot_peak_bw_fall": float(F[F[:, 0] >= cut][:, 1:].max()) if fall is not None and (F[:, 0] >= cut).any()
            else None}


def stops_report(results, names):
    lines = ["range stops (robust mix, arms random + 5 N s palm impulses; normal = not within 1 s of a fall):"]
    for env in list(ENVELOPES) + ["back"]:
        R = [r for r in results if r["kind"] == "stops" and r["env"] == env]
        if not R:
            continue
        mins = sum(r["normal_s"] for r in R) / 60.0
        rated = np.array(R[0]["rated_nm"])
        ev = [e for r in R for e in r["events"]]
        falls = sum(r["fell"] is not None for r in R)
        lines.append(f"{env}: {mins:.1f} min normal, {falls} falls; foot force peak {max(r['foot_peak_bw_normal'] for r in R):.2f} "
                     f"BW (99.9 %: {np.percentile([r['foot_p999_bw_normal'] for r in R], 95):.2f} BW, the 95th "
                     f"percentile over episodes); in falls {max([r['foot_peak_bw_fall'] or 0 for r in R]):.2f} BW")
        lines.append("  | joint | events normal | per min | ms at the stop | peak stop torque N m (normal) | rated N m | "
                     "events > rated | events in falls, peak |")
        for j in range(29):
            nm = [e for e in ev if e[1] == j and not e[4]]
            fl = [e for e in ev if e[1] == j and e[4]]
            if not nm and not fl:
                continue
            pk = max([e[2] for e in nm] or [0.0])
            lines.append(f"  | {names[j]} | {len(nm)} | {len(nm) / max(mins, 1e-9):.2f} | "
                         f"{sum(r['ms_in_stop'][j] for r in R)} | {pk:.0f} | {rated[j]:.0f} | "
                         f"{sum(e[2] > rated[j] for e in nm)} | {len(fl)}, {max([e[2] for e in fl] or [0]):.0f} |")
    return "\n".join(lines)


def legs_report(results):
    lines = ["leg-leg contacts (robust mix, arms random + 5 N s palm impulses; fall: within 1 s of a fall):",
             "| mix | normal min | events normal | per min | peak 1 ms N (max / p95) | peak 10 ms N (max) | "
             "> 500 N (1 ms / 10 ms) | falls | events in falls | fall peak 1 ms N |", "|---|" + "---|" * 9]
    for env in list(ENVELOPES) + ["back"]:
        R = [r for r in results if r["kind"] == "legs" and r["env"] == env]
        if not R:
            continue
        ev = [e for r in R for e in r["events"]]
        nm = [e for e in ev if not e["fall"]]
        fl = [e for e in ev if e["fall"]]
        mins = sum(r["normal_s"] for r in R) / 60.0
        pk = np.array([e["peak_n"] for e in nm]) if nm else np.zeros(1)
        p10 = np.array([e["peak10_n"] for e in nm]) if nm else np.zeros(1)
        lines.append(f"| {env} | {mins:.1f} | {len(nm)} | {len(nm) / max(mins, 1e-9):.2f} | {pk.max():.0f} / "
                     f"{np.percentile(pk, 95):.0f} | {p10.max():.0f} | {int((pk > 500).sum())} / {int((p10 > 500).sum())} "
                     f"| {sum(r['fell'] is not None for r in R)} | {len(fl)} | "
                     f"{max([e['peak_n'] for e in fl] or [0]):.0f} |")
        by = {}
        for e in nm:
            b = by.setdefault(e["mode"], [0, 0.0])
            b[0] += 1
            b[1] = max(b[1], e["peak_n"])
        lines.append(f"  {env} cross-check: selfcollision.Monitor leg-pair events {sum(r['monitor_legs'] for r in R)}, "
                     f"peak {max(r['monitor_legs_peak_n'] for r in R):.0f} N; ours {len(ev)}")
        lines.append(f"  {env} normal events by command mode (count, max N): " +
                     ", ".join(f"{k} {v[0]} / {v[1]:.0f}" for k, v in sorted(by.items())))
        top = sorted(nm, key=lambda e: -e["peak_n"])[:5]
        lines.append(f"  {env} worst normal events: " + "; ".join(
            f"{e['mode']} cmd ({e['cmd'][0]:.2f}, {e['cmd'][1]:.2f}, {e['cmd'][2]:.2f}) {e['peak_n']:.0f} N "
            f"(10 ms {e['peak10_n']:.0f}, {e['ms']} ms, {'L-R' if e['cross'] else 'same leg'})" for e in top))
    return "\n".join(lines)


RUNNER_WALKING = {"vx_max_m_s": 3.0, "vy_max_m_s": 1.0, "wz_max_rad_s": 2.3, "accel_m_s2": 4.0, "vy_gain": 0.95,
                  "min_speed_m_s": 0.0, "min_turn_rad_s": 0.8, "heading_gain_1_s": 3.0, "lag": (0.3, 0.3, 0.2)}
# the navigator's model of the runner (navigate.py; our first estimate from the step tests, for the dash test)


def falcon_walking() -> dict:
    import tomllib
    import navigate as NV
    w = dict(tomllib.loads((SPORT / "sport.toml").read_text())["walking"]["falcon"])
    w["lag"] = NV.LAG
    return w


def plan_runs(walker, weights, quick):
    runs = []
    add = lambda f, *a: runs.append((f, a + (len(runs),)))
    if walker == "runner":
        fwd, back, side = [1.0, 2.0, 2.5, 3.0, 3.3], [-0.5, -0.9, -1.2, -1.5, -2.0, -2.5], [0.5, 0.75, 1.0, 1.2, 1.4]
        turn = [1.0, 1.57, 2.3, 2.5]
    else:
        fwd, back, side, turn = [0.5, 0.8], [-0.5, -0.8], [0.3, 0.5], [1.0, 1.57]
    cmds = [(v, 0.0, 0.0) for v in fwd + back] + [(0.0, v, 0.0) for v in side] + [(0.0, -0.75, 0.0)] + \
           [(0.0, 0.0, w) for w in turn] + [(1.5, 0.0, 1.57), (1.5, 0.75, 0.0), (-0.8, 0.75, 0.0)]
    for c in cmds:
        for dist in (False, True):
            add(run_track, c, dist, walker, weights)
    if walker == "runner":
        steps = [(2.0, 0, 0), (2.5, 0, 0), (3.0, 0, 0), (-0.9, 0, 0), (-1.2, 0, 0), (-1.5, 0, 0), (-2.0, 0, 0),
                 (-2.5, 0, 0), (0, 0.75, 0),
                 (0, -0.75, 0), (0, 1.0, 0), (0, -1.0, 0), (1.5, 0.75, 0), (-0.8, 0.75, 0), (0, 0, 2.3)]
        accels, walking = (50.0, 3.0), RUNNER_WALKING
    else:                                     # FALCON at its own limits (the match's [walking.falcon], navigate.LAG)
        steps = [(0.8, 0, 0), (-0.8, 0, 0), (0, 0.5, 0), (0, 0, 1.57)]
        accels, walking = (50.0, 2.0), falcon_walking()
    for c in steps:
        for acc, dist in ((accels[0], False), (accels[1], False), (accels[0], True)):
            add(run_step, c, acc, dist, walker, weights)
    for dist_m in ([2.0, 4.0] if quick else [1.0, 2.0, 3.0, 4.0]):
        for ang in (0.0, 45.0, 90.0, -90.0, 135.0, 180.0):
            for dist in (False, True):
                add(run_dash, dist_m, math.radians(ang), dist, walker, weights, walking)
    if walker == "runner" and (Runner(weights) if weights else Runner()).height is not None:     # v2: height
        for h in (0.55, 0.60, 0.65, 0.70, 0.78):
            for dist in (False, True):
                add(run_height, h, (0.0, 0.0, 0.0), dist, walker, weights)
        for h, c in ((0.60, (0.5, 0.0, 0.0)), (0.60, (0.0, 0.5, 0.0)), (0.60, (-0.5, 0.0, 0.0)), (0.65, (1.0, 0.0, 0.0)),
                     (0.67, (0.0, 0.0, 1.0)), (0.70, (1.5, 0.0, 0.0)), (0.75, (2.5, 0.0, 0.0))):
            for dist in (False, True):
                add(run_height, h, c, dist, walker, weights)
        envs = (("v2", 4 if quick else 80),)
    else:
        envs = (("safe", 4 if quick else 20), ("control", 4 if quick else 20))
        if TRAIN_CAP[1] > 1.5:
            envs += (("back", 4 if quick else 20),)
    for env, n in envs:
        for k in range(n):
            runs.append((run_robust, (env, k, walker, weights, 20.0)))
    return runs


def _call(job):
    f, a = job
    return f(a)


def summarize(results):
    agg = {"ms": 0, "clip_any": 0, "clip_joint": np.zeros(12), "over_speed": 0, "peak_speed_ratio": 0.0,
           "peak_tau_ratio": np.zeros(12), "slip": [], "selfcol_events": 0}
    for r in results:
        s = r.pop("stats")
        agg["ms"] += s["ms"]
        agg["clip_any"] += s["clip_any"]
        agg["clip_joint"] += np.array(s["clip_joint"])
        agg["over_speed"] += s["over_speed"]
        agg["peak_speed_ratio"] = max(agg["peak_speed_ratio"], s["peak_speed_ratio"])
        agg["peak_tau_ratio"] = np.maximum(agg["peak_tau_ratio"], s["peak_tau_ratio"])
        agg["slip"] += s["slip"]
        agg["selfcol_events"] += s["selfcol_events"]
        agg["selfcol_legs"] = agg.get("selfcol_legs", 0) + s["selfcol_legs"]
        agg["selfcol_legs_peak_n"] = max(agg.get("selfcol_legs_peak_n", 0.0), s["selfcol_legs_peak_n"])
        agg["p10"] = np.maximum(agg.get("p10", np.zeros(2)), s["power_peak10_w"])
        agg["p1s"] = np.maximum(agg.get("p1s", np.zeros(2)), s["power_peak1s_w"])
        if r["kind"] == "robust":
            agg.setdefault("p10_robust", []).append(s["power_peak10_w"])
            agg.setdefault("p1s_robust", []).append(s["power_peak1s_w"])
    slip = np.array(agg["slip"]) if agg["slip"] else np.zeros(1)
    legs = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
    per = agg["clip_joint"] / max(agg["ms"], 1)
    motors = {"leg_torque_cut_any": agg["clip_any"] / max(agg["ms"], 1),
              "leg_torque_cut_per_joint": {f"{s}_{j}": round(float(per[6 * i + k]), 4)
                                           for i, s in enumerate(("L", "R")) for k, j in enumerate(legs)},
              "leg_over_speed": agg["over_speed"] / max(agg["ms"], 1),
              "leg_peak_speed_ratio": agg["peak_speed_ratio"],
              "leg_peak_torque_ratio": {f"{s}_{j}": round(float(agg["peak_tau_ratio"][6 * i + k]), 3)
                                        for i, s in enumerate(("L", "R")) for k, j in enumerate(legs)},
              "foot_slip_mean_m_s": float(slip.mean()), "foot_slip_p95_m_s": float(np.percentile(slip, 95)),
              "selfcol_events": agg["selfcol_events"], "selfcol_legs_events": agg.get("selfcol_legs", 0),
              "selfcol_legs_peak_n": agg.get("selfcol_legs_peak_n", 0.0), "physics_ms": agg["ms"],
              "power_peak10_w_legs_all": agg.get("p10", np.zeros(2)).tolist(),
              "power_peak1s_w_legs_all": agg.get("p1s", np.zeros(2)).tolist(),
              "power_robust_p95_peak10_legs_all": np.percentile(agg.get("p10_robust", [[0, 0]]), 95, axis=0).tolist(),
              "power_robust_p95_peak1s_legs_all": np.percentile(agg.get("p1s_robust", [[0, 0]]), 95, axis=0).tolist()}
    return motors


def report(results, motors):
    lines = ["track (steady speed, last 3 s of 8 s; arms rest | arms random + 5 N s impulses):"]
    tr = [r for r in results if r["kind"] == "track"]
    for c in sorted({tuple(r["cmd"]) for r in tr}, key=lambda c: (abs(c[1]) > 0, abs(c[2]) > 0, c)):
        cells = []
        for dist in (False, True):
            r = next(x for x in tr if tuple(x["cmd"]) == c and x["disturbed"] == dist)
            cells.append("FALL %.1fs" % r["fell"] if r["fell"] is not None else
                         "vx %.2f vy %.2f wz %.2f" % (r["vx"], r["vy"], r["wz"]))
        lines.append(f"  cmd {c}: {cells[0]} | {cells[1]}")
    f = lambda x: "-" if x is None else "%.2f" % x
    st = [r for r in results if r["kind"] == "step"]
    if st:
        lines.append("step from standing (cmd, arbiter accel limit, disturbed): steady | t10 t90 | 1 s distance | "
                     "stop time, stop distance, drift to the end")
        for r in st:
            head = f"  {tuple(r['cmd'])} a={r['accel']:g} {'D' if r['disturbed'] else '-'}: "
            if r["fell"] is not None:
                lines.append(head + f"FALL at {r['fell']:.2f}s")
            else:
                lines.append(head + f"{r['steady']:.2f} | {f(r['t10'])} {f(r['t90'])} s | {f(r['dist_1s'])} m | "
                             f"{f(r['t_stop'])} s {f(r['stop_dist'])} m {f(r['end_dist'])} m")
    da = [r for r in results if r["kind"] == "dash"]
    if da:
        lines.append("dash to a goal (navigate.py, facing +x; distance m, direction deg, disturbed): within 20 cm, "
                     "10 cm, there (5 cm, still) s | overshoot m | drift 2 s m")
        for r in da:
            head = f"  {r['dist']:g} m {r['ang_deg']:4d} {'D' if r['disturbed'] else '-'}: "
            lines.append(head + (f"FALL at {r['fell']:.2f}s" if r["fell"] is not None else
                                 f"{f(r['t20cm'])} {f(r['t10cm'])} {f(r['arrive_s'])} s | {r['overshoot_m']:.2f} m | "
                                 f"{f(r.get('drift_2s_m'))} m"))
    hh = [r for r in results if r["kind"] == "height"]
    if hh:
        lines.append("height (command h, cmd, disturbed): pelvis z mean / std over the last 3 s | speed | time to 3 cm")
        for r in hh:
            head = f"  h {r['h']:.2f} {tuple(r['cmd'])} {'D' if r['disturbed'] else '-'}: "
            lines.append(head + (f"FALL at {r['fell']:.2f}s" if r["fell"] is not None else
                                 f"{r['z']:.3f} / {r['z_std']:.3f} | vx {r['vx']:.2f} vy {r['vy']:.2f} | "
                                 f"{f(r['t_reach'])} s"))
    rb = [r for r in results if r["kind"] == "robust"]
    for env in dict.fromkeys(r["env"] for r in rb):
        x = [r for r in rb if r["env"] == env]
        if x:
            falls = [r["fell"] for r in x if r["fell"] is not None]
            lines.append(f"robust {env}: {len(falls)} falls in {len(x)} x 20 s episodes " +
                         (f"(at {', '.join('%.1f' % f for f in falls)} s)" if falls else ""))
    lines.append("motors: " + json.dumps(motors))
    return "\n".join(lines)


def main():
    global TRAIN_CAP
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=None)
    p.add_argument("--walker", default="runner", choices=["runner", "falcon_legs"])
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--legs", type=float, default=0.0, help="only the leg-leg contact study: minutes per mix")
    p.add_argument("--mixes", default="safe,control", help="the leg-contact study's command mixes (safe, control, v2, back)")
    p.add_argument("--stops", type=float, default=0.0, help="only the range-stop / foot-force study: minutes per mix")
    p.add_argument("--back", type=float, default=TRAIN_CAP[1], help="the backward cap (m/s) of every run")
    a = p.parse_args()
    TRAIN_CAP = (TRAIN_CAP[0], a.back) + TRAIN_CAP[2:]           # before the pool: the workers inherit it
    if a.stops > 0:
        n = int(math.ceil(a.stops * 60 / 20.0))
        jobs = [(run_stops, (env, k, a.walker, a.weights, 20.0)) for env in a.mixes.split(",") for k in range(n)]
        with Pool(a.jobs) as pool:
            res = pool.map(_call, jobs, chunksize=1)
        from bodies.control.arbiter import layout
        print(stops_report(res, layout(RB.B)[0]))
        if a.out:
            Path(a.out).write_text(json.dumps({"weights": a.weights, "results": res}))
        return
    if a.legs > 0:
        n = int(math.ceil(a.legs * 60 / 20.0))
        jobs = [(run_legs, (env, k, a.walker, a.weights, 20.0)) for env in a.mixes.split(",") for k in range(n)]
        with Pool(a.jobs) as pool:
            res = pool.map(_call, jobs, chunksize=1)
        print(legs_report(res))
        if a.out:
            Path(a.out).write_text(json.dumps({"weights": a.weights, "results": res}, indent=1))
        return
    runs = plan_runs(a.walker, a.weights, a.quick)
    t0 = time.time()
    with Pool(a.jobs) as pool:
        results = pool.map(_call, runs, chunksize=1)
    motors = summarize(results)
    txt = report(results, motors)
    print(txt)
    print(f"({len(runs)} runs, {time.time() - t0:.0f} s)")
    if a.out:
        Path(a.out).write_text(json.dumps({"walker": a.walker, "weights": a.weights, "results": results,
                                           "motors": motors}, indent=1))


if __name__ == "__main__":
    main()
