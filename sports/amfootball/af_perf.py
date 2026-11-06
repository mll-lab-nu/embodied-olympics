"""x1 speed of the 16-robot amfootball world (WS4, INTERFACES §5): the per-robot Python of one control step in a few
numpy passes. Every helper here is BIT-IDENTICAL to the code it stands for (the same element-wise float operations in
the same order: tests/test_af_perf.py compares them with the per-robot path step by step; the goldens hold):

  BatchPD       every robot's platform PD for one physics step: JointPD.write (bodies/vendor_body.py, the latency
                queue, the PD law) and its output stage Actuators.write (bodies/servo.py: the torque-speed envelope,
                the torque limit, the implicit damping) on all robots' joints concatenated. Only for the stage this
                sport uses (no joint sensing, the platform's fixed gains, no feed-forward, implicit damping, no rate
                limit, no thermal or bus model); any other PD (or one with an instance override) goes its own way.
                Per 8v8 control step: 64 per-robot writes (~1.5 ms) -> 4 passes (~0.2 ms).
  share_nets    the skill policies' weights loaded once per file and shared by every robot's Skill instance. Each
                robot kept its own copy (16 x 1.7 MB of float64 per skill), which thrashed the cache: ~0.15 ms per
                MLP call in the world against ~0.03 ms from cache. The arithmetic (one matrix-vector product per
                layer and robot) is untouched.
  Timer         AMFOOTBALL_PROFILE=1 phase timers (World.prof).

The contact digest's vectorised accumulation lives in af_contact.py (WS4 internals of WS1's API).
"""
from __future__ import annotations

import os
import time

import numpy as np


# ---------------------------------------------------------------------------------------------------------- PD
def _pd_eligible(pd) -> bool:
    """A JointPD whose write() BatchPD reproduces exactly: the class methods (no instance overrides), no sensing,
    implicit damping, an envelope-or-none stage without rate limit, thermal or bus model."""
    try:
        from bodies.vendor_body import JointPD
        from bodies.servo import Actuators
    except ImportError:                                  # the assembled simulator: bodies/ beside sport/
        return False
    a = pd.act
    return (type(pd).write is JointPD.write and type(a).write is Actuators.write
            and type(a).limit is Actuators.limit and type(a)._curve is Actuators._curve
            and not {"write", "check", "_clip"} & vars(pd).keys()
            and not {"write", "limit", "_curve"} & vars(a).keys()
            and pd.sense is None and a.implicit and a.step_max is None and a.thermal is None and a.power is None
            and a.inertia is not None and float(a.dt) > 0)


class BatchPD:
    """All robots' platform PD for one physics step in one pass: write(d, targets) == for r in order:
    pds[r].write(d, targets[r]) (JointPD.write with only q_target: the platform's gains, qd_target 0, no
    feed-forward), bit for bit, the latency queues, the stages' torques and counters as each PD keeps them."""

    def __init__(self, pds: dict, order):
        self.pds, self.order = pds, list(order)
        self.ok = all(_pd_eligible(pds[r]) for r in self.order) and len({float(pds[r].act.dt) for r in self.order}) == 1
        self._key = None

    def _consts(self):
        P = [self.pds[r] for r in self.order]
        key = tuple((id(p), id(p.act), id(p.kp), id(p.kd), id(p.act.tau_max), id(p.act.env), id(p.act.inertia),
                     id(p.act._bias[0])) for p in P)
        if key != self._key:
            cat = np.concatenate
            flats = {(p.act._bias[0].__array_interface__["data"][0], p.act._bias[0].size) for p in P}
            if len(flats) != 1:                       # one flat view of the model's actuator_biasprm
                self.ok = False
            c = dict(qadr=cat([p.qadr for p in P]), vadr=cat([p.vadr for p in P]), avadr=cat([p.act.vadr for p in P]),
                     aid=cat([p.act.aid for p in P]), ix=cat([p.act._bias[1] for p in P]), flat=P[0].act._bias[0],
                     kp=cat([p.kp for p in P]), kd=cat([p.kd for p in P]), tau_max=cat([p.act.tau_max for p in P]),
                     inertia=cat([p.act.inertia for p in P]), dt=float(P[0].act.dt))
            envs = [p.act.env is not None for p in P]
            if all(envs):
                cc = [p.act._curve() for p in P]
                c["curve"] = tuple(cat([x[f] for x in cc]) for f in range(5))
            elif any(envs):
                c["mixed_env"] = True
            n = [len(p.act.aid) for p in P]
            c["seg"] = [slice(o, o + k) for o, k in zip(np.cumsum([0] + n[:-1]), n)]
            c["even"] = len(set(n)) == 1
            for p in P:                                   # the copied constants frozen: an in-place change of a
                for x in (p.kp, p.kd, p.act.tau_max, p.act.inertia, *(p.act._curve() if p.act.env is not None
                                                                         else ())):
                    x.flags.writeable = False             # PD's gains or limits would raise, never silently differ
            self._c, self._key = c, key
        return self._c

    def write(self, d, targets: dict):
        if not self.ok:
            for r in self.order:
                self.pds[r].write(d, targets[r])
            return
        c = self._consts()
        if not self.ok or c.get("mixed_env"):
            for r in self.order:
                self.pds[r].write(d, targets[r])
            return
        P = [self.pds[r] for r in self.order]
        for p in P:                                       # a queued command with more than q_target (qd target, gains,
            for e in p.queue:                             # feed-forward: never in this sport): the per-robot path
                if e[1] is not None or e[2] is not None or e[3] is not None or e[4] is not None:
                    for r in self.order:
                        self.pds[r].write(d, targets[r])
                    return
        tg = []
        for p, r in zip(P, self.order):                   # JointPD.write: the latency queue (q_target only)
            p.queue.append((np.asarray(targets[r], float).copy(), None, None, None, None))
            p.target = p.queue.pop(0)[0]
            tg.append(p.target)
        target = np.concatenate(tg)
        q, qd = d.qpos[c["qadr"]], d.qvel[c["vadr"]]
        tau = c["kp"] * (target - q) + c["kd"] * (0.0 - qd)
        # Actuators.write (the implicit stage: the envelope, the torque limit, the implicit damping)
        t = t_in = tau
        aqd = d.qvel[c["avadr"]]
        tmax = c["tau_max"]
        env_hit = None
        if "curve" in c:
            X1, X1s, D, Y1, Y2m = c["curve"]
            a = np.abs(aqd)
            fall = np.minimum(np.maximum(1.0 - (a - X1s) / D, 0.0), 1.0)
            k = np.where(a < X1, 1.0, fall)
            along, against = np.minimum(Y1 * k, tmax), Y2m
            lim = np.where(t * aqd > 0, along, against)
            cl = np.minimum(np.maximum(t, -lim), lim)
            env_hit = (np.abs(cl) < np.abs(t) - 1e-12) & (lim < tmax)
            t = cl
        cl = np.minimum(np.maximum(t, -tmax), tmax)
        tq_hit = cl != t
        t = cl
        free = t == t_in
        free |= (t * aqd < 0) & (np.abs(aqd) * c["inertia"] < c["dt"] * np.abs(t))
        kk = np.where(free, c["kd"], 0.0)
        c["flat"][c["ix"]] = -kk
        d.ctrl[c["aid"]] = t + kk * aqd
        if c["even"]:
            nr = len(P)
            eh = env_hit.reshape(nr, -1).any(1) if env_hit is not None else None
            th = tq_hit.reshape(nr, -1).any(1)
        for i, (p, sl) in enumerate(zip(P, c["seg"])):
            a = p.act
            st = a.stats
            st["steps"] += 1
            if env_hit is not None:
                st["envelope_clipped"] += int(eh[i] if c["even"] else env_hit[sl].any())
            st["torque_clipped"] += int(th[i] if c["even"] else tq_hit[sl].any())
            if a._nt[0] is not a.tau_max:
                a._nt = (a.tau_max, -a.tau_max)
            a.tau = t[sl]


# ------------------------------------------------------------------------------------------------- skill nets
_NETS: dict = {}


def share_nets(skill_sets) -> int:
    """Every Skill's Net (skills.Net) of the same file shares one set of weight arrays (read-only in use). Returns
    the number of nets re-pointed. Arrays are shared only when equal (same file, same content)."""
    n = 0
    for skl in skill_sets:
        for sk in skl.values():
            net, path = getattr(sk, "net", None), getattr(sk, "path", None)
            if net is None or path is None or not all(hasattr(net, a) for a in ("W", "b", "mean", "std", "eps")):
                continue
            try:
                st = os.stat(path)
            except OSError:
                continue
            key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
            first = _NETS.get(key)
            if first is None:
                _NETS[key] = net
                for a in list(net.W) + list(net.b) + [net.mean, net.std]:
                    a.flags.writeable = False
                continue
            if first is net:
                continue
            same = (len(first.W) == len(net.W) and first.eps == net.eps
                    and all(np.array_equal(x, y) for x, y in zip(first.W + first.b + [first.mean, first.std],
                                                                net.W + net.b + [net.mean, net.std])))
            if same:
                net.W, net.b, net.mean, net.std = first.W, first.b, first.mean, first.std
                n += 1
    return n


class Timer:
    """World.prof phase timers (AMFOOTBALL_PROFILE=1): with t.lap("name") after each phase, prof[name + "_ms"] sums
    the milliseconds since the previous lap."""

    def __init__(self, prof):
        self.prof = prof
        self.t = time.perf_counter()

    def lap(self, name):
        t = time.perf_counter()
        k = name + "_ms"
        self.prof[k] = self.prof.get(k, 0.0) + 1000.0 * (t - self.t)
        self.t = t


def enabled() -> bool:
    """AMFOOTBALL_FASTPATH=0 turns the batched paths off (the per-robot code runs; a check, never official)."""
    return os.environ.get("AMFOOTBALL_FASTPATH", "1") != "0"
