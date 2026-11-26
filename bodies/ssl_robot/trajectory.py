"""Reference trajectories of the SSL robot's base (body.py Rig.set_base_target): acceleration-limited bang-bang
profiles, the SSL teams' standard (TIGERs plan "bang-bang trajectories", S1 / Sumatra BangBangTrajectory2D).

The reference only shapes the motion (arrive at a time, arrive moving): the limits themselves are enforced by
bodies/servo.py PlanarBase, which follows this reference every physics step (speed, acceleration and jerk on the
norm in the robot's frame). numpy only.
"""
from __future__ import annotations

import math

import numpy as np

from . import native as _native_mods

# Plan2D._sync_T in C (core/native/traj.c), the same float operations bit for bit; None = Python
_native_sync_T = getattr(_native_mods.load("_ro_traj"), "sync_T", None)


class BangBang1D:
    """The time-optimal 1D profile from (s0, v0) to (s1, v1) with |v| <= V, |a| <= A: up to three segments
    (accelerate, cruise, accelerate), each (duration, acceleration)."""

    def __init__(self, s0, v0, s1, v1, V, A):
        self.s0, self.v0 = float(s0), float(v0)
        V, A = max(float(V), 1e-9), max(float(A), 1e-9)
        v0 = min(max(float(v0), -V), V)                        # np.clip on a scalar, without numpy's overhead
        v1 = min(max(float(v1), -V), V)
        self.v0c = v0
        ds = float(s1) - float(s0)
        self.seg = self._plan(ds, v0, v1, V, A)
        self.T = sum(t for t, _ in self.seg)
        self.v1 = v1

    @staticmethod
    def _plan(ds, v0, v1, V, A):
        d_direct = (v0 + v1) / 2.0 * abs(v1 - v0) / A          # the distance of the direct velocity change
        sgn = 1.0 if ds >= d_direct else -1.0                   # first accelerate up (+) or down (-)
        ds_, v0_, v1_ = sgn * ds, sgn * v0, sgn * v1           # mirrored: first phase accelerates up
        r2 = A * ds_ + 0.5 * (v0_ * v0_ + v1_ * v1_)
        r = math.sqrt(max(0.0, r2))
        vp = -r if (-r >= max(v0_, v1_) - 1e-12) else r          # the lower peak when both are valid: shorter
        vp = max(vp, v0_, v1_)
        segs = []
        if vp > V:                                              # cruise at V
            t1 = (V - v0_) / A
            t3 = (V - v1_) / A
            d1 = (V * V - v0_ * v0_) / (2 * A)
            d3 = (V * V - v1_ * v1_) / (2 * A)
            tc = max(0.0, (ds_ - d1 - d3) / V)
            segs = [(t1, A), (tc, 0.0), (t3, -A)]
        else:
            segs = [((vp - v0_) / A, A), (0.0, 0.0), ((vp - v1_) / A, -A)]
        return [(max(0.0, t), sgn * a) for t, a in segs]

    @staticmethod
    def duration(s0, v0, s1, v1, V, A):
        """BangBang1D(s0, v0, s1, v1, V, A).T without building the profile (Plan2D's searches; the arguments as
        Python floats): the same arithmetic as __init__ and _plan, bit for bit"""
        V = 1e-9 if 1e-9 > V else V                             # max(V, 1e-9), min / max below: Python's own
        A = 1e-9 if 1e-9 > A else A                             # comparisons (NaN included), without the calls
        v0 = -V if v0 < -V else (V if v0 > V else v0)
        v1 = -V if v1 < -V else (V if v1 > V else v1)
        ds = s1 - s0
        d_direct = (v0 + v1) / 2.0 * abs(v1 - v0) / A
        sgn = 1.0 if ds >= d_direct else -1.0
        ds_, v0_, v1_ = sgn * ds, sgn * v0, sgn * v1
        r2 = A * ds_ + 0.5 * (v0_ * v0_ + v1_ * v1_)
        r = math.sqrt(max(0.0, r2))
        vp = -r if (-r >= max(v0_, v1_) - 1e-12) else r
        vp = max(vp, v0_, v1_)
        if vp > V:
            t1 = (V - v0_) / A
            t3 = (V - v1_) / A
            d1 = (V * V - v0_ * v0_) / (2 * A)
            d3 = (V * V - v1_ * v1_) / (2 * A)
            tc = max(0.0, (ds_ - d1 - d3) / V)
            return 0 + max(0.0, t1) + max(0.0, tc) + max(0.0, t3)
        return 0 + max(0.0, (vp - v0_) / A) + max(0.0, 0.0) + max(0.0, (vp - v1_) / A)

    def at(self, t):
        """(position, velocity) at time t >= 0 (after the end: moving on at the final velocity)"""
        s, v = self.s0, self.v0c
        rem = max(0.0, float(t))
        for dur, a in self.seg:
            h = min(rem, dur)
            s += v * h + 0.5 * a * h * h
            v += a * h
            rem -= h
            if rem <= 0.0:
                return s, v
        return s + v * rem, v


class Plan2D:
    """A 2D reference in the world frame: two 1D profiles whose limits split V and A by an angle alpha so that both
    axes arrive together (TIGERs' synchronisation); the norm of the reference's velocity and acceleration stays
    within V and A. With a requested duration (arrive at t), the speed limit is lowered until the profile takes that
    long (or as long as it can)."""

    def __init__(self, p0, v0, p1, v1, V, A, duration=None):
        p0, v0, p1, v1 = (np.asarray(x, float) for x in (p0, v0, p1, v1))
        self.p0, self.p1, self.v1 = p0, p1, v1
        self.fastest = self._sync(p0, v0, p1, v1, V, A)
        self.x, self.y = self.fastest
        T_min = max(self.x.T, self.y.T)
        self.T_min = T_min
        self.slowed = False
        if duration is not None and duration > T_min + 1e-3:
            vmin = float(np.linalg.norm(v1))                     # cannot cruise slower than the final speed
            lo, hi = max(vmin, 0.02 * V), V
            best = None
            for _ in range(30):                                  # the durations only (_sync_T): the profiles
                mid = 0.5 * (lo + hi)                            # of the chosen speed are built once, below
                T = self._sync_T(p0, v0, p1, v1, mid, A)[0]
                if T > duration:
                    lo, best = mid, mid
                else:
                    hi = mid
            x, y = self._sync(p0, v0, p1, v1, hi, A)
            if max(x.T, y.T) <= duration + 1e-3 or best is None:
                self.x, self.y = x, y
            else:
                self.x, self.y = self._sync(p0, v0, p1, v1, best, A)
            self.slowed = True
        self.T = max(self.x.T, self.y.T)

    @staticmethod
    def _sync_T(p0, v0, p1, v1, V, A):
        """(max(x.T, y.T), the angle alpha) of _sync's profiles, from the durations alone (BangBang1D.duration)"""
        x0, xv0, x1, xv1 = float(p0[0]), float(v0[0]), float(p1[0]), float(v1[0])
        y0, yv0, y1, yv1 = float(p0[1]), float(v0[1]), float(p1[1]), float(v1[1])
        if _native_sync_T is not None and type(V) is float and type(A) is float:   # (numpy scalars: the Python path)
            return _native_sync_T(x0, xv0, x1, xv1, y0, yv0, y1, yv1, V, A)
        dur = BangBang1D.duration
        cos, sin = math.cos, math.sin
        lo, hi = 1e-3, math.pi / 2 - 1e-3
        mid = math.pi / 4
        for _ in range(24):                                     # x gets less with a larger alpha: Tx up, Ty down
            mid = 0.5 * (lo + hi)
            c, s = cos(mid), sin(mid)
            tx = dur(x0, xv0, x1, xv1, V * c, A * c)
            ty = dur(y0, yv0, y1, yv1, V * s, A * s)
            if tx > ty:
                hi = mid
            else:
                lo = mid
        return max(tx, ty), mid

    @staticmethod
    def _sync(p0, v0, p1, v1, V, A):
        """the two 1D profiles whose limits split V and A by the angle alpha (a bisection on alpha: both axes arrive
        together); the bisection runs on the durations (_sync_T), the profiles are built at its last angle"""
        al = Plan2D._sync_T(p0, v0, p1, v1, V, A)[1]
        c, s = math.cos(al), math.sin(al)
        return (BangBang1D(p0[0], v0[0], p1[0], v1[0], V * c, A * c),
                BangBang1D(p0[1], v0[1], p1[1], v1[1], V * s, A * s))

    def at(self, t):
        """(position (2,), velocity (2,)) in the world frame at time t after the plan's start"""
        sx, vx = self.x.at(t)
        sy, vy = self.y.at(t)
        if t > self.T:                                          # after arrival: move on at the final velocity
            dt = t - self.T
            return self.p1 + self.v1 * dt, self.v1.copy()
        return np.array([sx, sy]), np.array([vx, vy])
