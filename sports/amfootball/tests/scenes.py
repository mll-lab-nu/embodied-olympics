"""WS2's measurement scenes for the platform contact skills (af_skills.py; INTERFACES §4): how often a tackle downs
the ball carrier, how often the tackler falls, how many robots are still down (and in a pile) 10 s later, blockers'
falls, get-ups under / beside another robot. CPU, no referee (the world's fall / get-up bookkeeping only), every pair
on its own patch of the field (TEAM_SIZE pairs per world).

    python3 sport/tests/scenes.py tackle 6 [CARRIER=tuck] [TACKLER=skill|walk|spikewrap] ...   (in an assembled sim)
    from scenes import tackle_trials, block_trials, pile_trials

tackle   carrier A_j runs +x for RUN_S s (CARRIER: tuck = af_skills protect without the cover arm, as the world's
         hold; protect = + the free arm covering; stiff = + a stiff-arm toward a near tackler; walk = no overlay);
         MIX=1 (default): per pair and trial a head-on (tackler 4-5.5 m ahead, facing it), side (2.5-4.5 m ahead along
         its path, 1.5-2.5 m to a side, facing the path) or chase start (1-1.5 m behind), the carrier at 1.0-1.8 m/s
         (chase 0.8-1.2); MIX=0: the first version's fixed head-on / side starts at CV m/s. The tackler waits T_GO s
         (the carrier is running by then), then runs TACKLER on the carrier's true relative state (+ NOISE m of position
         noise; LAT control steps old, EXTRAP=1 extrapolated by its velocity): skill = af_skills tackle, native = the
         world's dispatch (tackle commands every 5 steps), walk = the AMFOOTBALL spike's pursuit, spikewrap = the
         spike's WRAP (CATCH_POSE inside 1.2 m, arms not hidden); then everyone stands HOLD_S s. Per pair: contact,
         carrier down (D4: a geom other than feet / hands on the floor), forward progress stopped (in contact for 1 s
         and < 0.15 m beyond the second's start), tackler down, still down at the end, pile at the end (both down and
         touching).
block    pairs 1.4 m apart walk into each other at BV m/s (odd trials: B at half speed) for 4 s with the block skill
         (NOBLOCK=1: the walking skill alone), then stand 6 s: falls.
pile     pairs lying in a pile (0: A on its back, B face down across it; 1: A face down, B on its back across;
         2: side by side on their sides, touching; 3: B face down on A lengthwise): get-up within 10 s / 20 s.
Options (key=val): CV=1.5 RUN_S=6 HOLD_S=10 TACKLER=skill CARRIER=tuck NOISE=0 SEED=1 BV=0.8.
skill_us: mean wall time of one skill call (us) per kind (loco: the walking skill alone), for WS4's budget.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

OPT0 = dict(CV=1.5, RUN_S=6.0, HOLD_S=10.0, TACKLER="skill", NOISE=0.0, SEED=1, CARRIER="tuck", BV=0.8, LAT=0, EXTRAP=0,
            SEP=0.32, T_GO=0.8, MIX=1)


class Bench:
    def __init__(self, seed=1):
        import af_world as F
        import af_scene as SC
        import af_skills as AS
        self.F, self.SC, self.AS = F, SC, AS
        w = self.w = F.World(seed=int(seed))
        self.m, self.d = w.m, w.d
        self.R = list(F.ROBOTS)
        self.N = SC.TEAM_SIZE
        self.A = [r for r in self.R if r[0] == "A"]
        self.B = [r for r in self.R if r[0] == "B"]
        w.spot_ball(0.0, -50.0)
        self.rng = np.random.default_rng(int(seed))
        w._referee = lambda pairs=None: [w._fall_step(r) for r in self.R]   # the fall / get-up bookkeeping only
        self.SK = {}
        for r in self.R:
            rb = w.rob[r]
            base = w.skl[r]
            if "tackle" not in base:            # (the world loads af_skills itself since amfootball-1)
                sk = AS.load(F.BODY_NAME, F.JOINT_NAMES, rb.lo, rb.hi, base=base)
                for k in ("loco", "getup", "tackle", "block", "protect"):
                    if k in sk:
                        base[k] = sk[k]
            self.SK[r] = base
        self.ctl, self.cost, self.state, self.target = {}, {}, {}, {}
        self.hist = []
        self.extrap = False
        self.cv = {}
        self.t0 = 0
        self.y0 = {}
        self._orig = w._skill_targets
        w._skill_targets = self._skill_targets
        self.slots = [(x0, y0) for x0 in (-8.0, 8.0) for y0 in (-6.0, -2.0, 2.0, 6.0)]
        self.slots += [(x0, y0) for x0 in (-15.0, 15.0) for y0 in (-6.0, -2.0, 2.0, 6.0)]

    # ------------------------------------------------------------------ the skill dispatch (as af_world's, §4)
    def _skill_targets(self, name):
        w, d, F = self.w, self.d, self.F
        if name not in self.ctl or w.fallen[name] is not None or w.sk[name]["mode"] != "loco":
            return self._orig(name)
        rb = w.rob[name]
        quat, wb, q, qd = rb.quat(d), rb.w_body(d), rb.q(d), rb.qd(d)
        if rb.head:
            q[rb.head], qd[rb.head] = F.HEAD_OBS_POSE[:len(rb.head)], 0.0
        t0 = time.perf_counter()
        kind, t = self.ctl[name](name, quat, wb, q, qd)
        c = self.cost.setdefault(kind, [0.0, 0])
        c[0] += time.perf_counter() - t0
        c[1] += 1
        if rb.head:
            t[rb.head] = F.HEAD_HOLD[:len(rb.head)]
        return t

    def rel(self, me, other, lat=0):
        """the other robot's trunk position and ground velocity in my heading frame; lat: its state lat control steps
        old (a perception latency)"""
        rb, ro, d = self.w.rob[me], self.w.rob[other], self.d
        yaw = rb.yaw(d)
        c, s = math.cos(yaw), math.sin(yaw)
        if lat and self.hist:
            j = max(0, len(self.hist) - 1 - int(lat))
            (ox, oy), (vx, vy) = self.hist[j][other]
            if self.extrap:                  # the caller extrapolates its estimate by its age (as the world should)
                age = (len(self.hist) - 1 - j) * self.F.CONTROL_DT
                ox, oy = ox + vx * age, oy + vy * age
        else:
            (ox, oy), (vx, vy) = ro.xy(d), ro.vel(d)
        dx, dy = ox - rb.xy(d)[0], oy - rb.xy(d)[1]
        return np.array([c * dx + s * dy, -s * dx + c * dy, c * vx + s * vy, -s * vx + c * vy])

    def reset_skills(self, r):
        for s in self.SK[r].values():
            if hasattr(s, "reset"):
                s.reset()

    def ground_bad(self):
        """robots with a geom other than the feet / hands on the floor in any physics substep of the last step (the
        world's contact digest, INTERFACES §5)"""
        return set(self.w.contacts.ground_bad)

    def touching(self):
        """(r1, r2) pairs of robots in contact in any physics substep of the last step"""
        out = set()
        for r, others in self.w.contacts.touch_any.items():
            for o in others:
                out.add((r, o))
                out.add((o, r))
        return out

    def el(self):
        return (self.w.k - self.t0) * self.F.CONTROL_DT

    # ------------------------------------------------------------------ controllers
    def carrier(self, opt):
        def f(name, quat, wb, q, qd):
            rb = self.w.rob[name]
            if self.el() < opt["RUN_S"]:
                err = self.F._wrap(0.0 - rb.yaw(self.d))
                want = np.array([self.cv.get(name, opt["CV"]), 0.0,
                                 float(np.clip(2.0 * err - (rb.xy(self.d)[1] - self.y0[name]), -1, 1))])
            else:
                want = np.zeros(3)
            sk = self.SK[name]
            if opt["CARRIER"] in ("protect", "tuck", "stiff") and "protect" in sk:
                sk["protect"].cover = opt["CARRIER"] == "protect"
                stiff = None
                if opt["CARRIER"] == "stiff":       # the free (left) arm out at a tackler within 1.5 m on the left
                    opp = [b for b, a in self.target.items() if a == name]
                    if opp:
                        r = self.rel(name, opp[0])
                        if math.hypot(r[0], r[1]) < 1.5 and r[1] > -0.1 and r[0] > -0.3:
                            stiff = "left"
                return "protect", sk["protect"].step(quat, wb, q, qd, want, "right", stiff)
            return "loco", sk["loco"].step(quat, wb, q, qd, want)
        return f

    def tackler(self, opt):
        def f(name, quat, wb, q, qd):
            tgt = self.target[name]
            rel = self.rel(name, tgt, opt["LAT"])
            if opt["NOISE"] > 0:
                rel[:2] += self.rng.normal(0, opt["NOISE"], 2)
            st = self.state[name]
            sk = self.SK[name]
            if self.el() < opt["T_GO"]:                 # the carrier gets going first (tackles meet a runner)
                return "loco", sk["loco"].step(quat, wb, q, qd, np.zeros(3))
            if self.el() >= opt["RUN_S"] or st.get("done"):
                return "loco", sk["loco"].step(quat, wb, q, qd, np.zeros(3))
            mode = opt["TACKLER"]
            if mode == "skill":
                tk = sk["tackle"]
                out = tk.step(quat, wb, q, qd, np.zeros(3), rel)
                st.setdefault("phases", set()).add(tk.phase[0])
                if tk.done():
                    st["done"] = True
                return "tackle", out
            dist = math.hypot(rel[0], rel[1])
            lead = rel[:2] + rel[2:] * min(1.0, dist / 3.0)
            err = math.atan2(lead[1], lead[0])
            vmax = 0.8 if (mode == "spikewrap" and dist < 1.2) else 2.0
            want = np.array([float(np.clip(1.5 * lead[0], -0.5, vmax)), float(np.clip(2.0 * lead[1], -1, 1)),
                             float(np.clip(3 * err, -2, 2))])
            t = sk["loco"].step(quat, wb, q, qd, want)
            if mode == "spikewrap" and dist < 1.2:
                rb = self.w.rob[name]
                for j, i in rb.arm.items():
                    t[i] = self.F.CATCH_POSE[j]
            return "walk", t
        return f

    def blocker(self, opt):
        def f(name, quat, wb, q, qd):
            rel = self.rel(name, self.target[name])
            v = opt["BV"] * self.state[name].get("bv", 1.0) if self.el() < 4.0 else 0.0
            want = np.array([v, 0.0, float(np.clip(2.0 * math.atan2(rel[1], rel[0]), -1.0, 1.0))])
            sk = self.SK[name]
            if "block" in sk and not opt.get("NOBLOCK"):
                return "block", sk["block"].step(quat, wb, q, qd, want)
            return "loco", sk["loco"].step(quat, wb, q, qd, want)
        return f

    def _advance(self, n, each=None):
        ms = []
        for k in range(n):
            t0 = time.perf_counter()
            self.w.advance()
            self.hist.append({r: (self.w.rob[r].xy(self.d), self.w.rob[r].vel(self.d)) for r in self.R})
            del self.hist[:-60]
            ms.append((time.perf_counter() - t0) * 1000)
            if each is not None:
                each(k)
        return ms

    # ------------------------------------------------------------------ scenes
    def tackle(self, ntr, opt):
        w, d, F, N = self.w, self.d, self.F, self.N
        rows, ms = [], []
        for tr in range(ntr):
            self.hist = []                   # no perception history across a re-placement
            self.t0 = w.k
            self.ctl.clear()
            self.state.clear()
            pairs = []
            kinds = {}
            for j in range(N):
                x0, y0 = self.slots[j]
                a, b = self.A[j], self.B[j]
                kind = ("head_on", "side", "chase")[(tr + j) % 3] if opt["MIX"] else ("head_on", "side")[tr % 2]
                kinds[(a, b)] = kind
                xc = x0 - 4.0
                w.place(a, xc, y0, 0.0)
                self.y0[a] = y0
                jit = self.rng.uniform(-0.3, 0.3)
                self.cv[a] = opt["CV"] if not opt["MIX"] else \
                    (self.rng.uniform(0.8, 1.2) if kind == "chase" else self.rng.uniform(1.0, 1.8))
                if kind == "side" and opt["MIX"]:
                    sgn = 1.0 if self.rng.random() < 0.5 else -1.0
                    w.place(b, xc + self.rng.uniform(2.5, 4.5), y0 + sgn * self.rng.uniform(1.5, 2.5),
                            -sgn * math.pi / 2)
                elif kind == "side":
                    w.place(b, x0 - 0.5 + jit, y0 + 2.0, -math.pi / 2)
                elif kind == "chase":
                    w.place(b, xc - self.rng.uniform(1.0, 1.5), y0 + jit, 0.0)
                elif opt["MIX"]:
                    w.place(b, xc + self.rng.uniform(4.0, 5.5), y0 + jit, math.pi)
                else:
                    w.place(b, x0 + 1.0 + jit, y0 + self.rng.uniform(-0.3, 0.3), math.pi)
                self.reset_skills(a)
                self.reset_skills(b)
                self.ctl[a] = self.carrier(opt)
                if opt["TACKLER"] == "native":       # the world's own dispatch: tackle commands every 5 steps
                    w._set_prog(b, {"type": "stand"})
                else:
                    self.ctl[b] = self.tackler(opt)
                self.target[b] = a
                self.state[b] = {}
                pairs.append((a, b))
            res = {p: dict(side=kinds[p] != "head_on", kind=kinds[p], contact=False, carrier_down=None,
                           carrier_fall=None, tackler_down=None,
                           tackler_fall=None, fp_stop=None, k_contact=None, x_contact=None) for p in pairs}
            hist = {p: [] for p in pairs}
            nk = int(round((opt["RUN_S"] + opt["HOLD_S"]) / F.CONTROL_DT))

            def each(k):
                el = k * F.CONTROL_DT
                if opt["TACKLER"] == "native" and k % 5 == 4 and el >= opt["T_GO"]:
                    for (a, b) in res:
                        if el < opt["RUN_S"] and w.prog[b]["type"] in ("stand", "tackle") \
                                and not self.state[b].get("go"):
                            j = max(0, len(self.hist) - 1 - int(opt["LAT"]))
                            (ox, oy), (vx, vy) = self.hist[j][a] if self.hist else (w.rob[a].xy(d), w.rob[a].vel(d))
                            if self.extrap and self.hist:   # the perception latency compensated by the caller
                                age = (len(self.hist) - 1 - j) * F.CONTROL_DT
                                ox, oy = ox + vx * age, oy + vy * age
                            to = F.to_team("B", np.array([ox, oy]))
                            tv = F.to_team("B", np.array([vx, vy])) - F.to_team("B", np.zeros(2))
                            w._set_prog(b, {"type": "tackle", "to": [float(x) for x in to],
                                            "tv": [float(x) for x in tv]})
                            if w.prog[b]["type"] == "tackle":
                                ph = w.skl[b]["tackle"].phase[0]
                                self.state[b]["phases"] = self.state[b].get("phases", set()) | {ph}
                        if w.prog[b]["type"] == "stand" and self.state[b].get("phases"):
                            self.state[b]["go"] = True       # the tackle ended: no new one this trial
                        if el >= opt["RUN_S"] and w.prog[b]["type"] == "tackle":
                            w._set_prog(b, {"type": "stand"})
                gb, tch = self.ground_bad(), self.touching()
                for (a, b), rr in res.items():
                    pa = w.rob[a].xy(d)
                    near = (a, b) in tch
                    if (a, b) in tch and not rr["contact"]:
                        rr["contact"], rr["k_contact"], rr["x_contact"] = True, k, float(pa[0])
                    if opt["T_GO"] <= el < opt["RUN_S"]:      # (a carrier falling in its run-up is no tackle)
                        for who, kd, kf in ((a, "carrier_down", "carrier_fall"), (b, "tackler_down", "tackler_fall")):
                            if who in gb and rr[kd] is None:
                                rr[kd] = round(el, 2)
                            if w.fallen[who] is not None and rr[kf] is None:
                                rr[kf] = round(el, 2)
                        h = hist[(a, b)]
                        h.append((float(pa[0]), near))
                        if len(h) >= 50 and all(x[1] for x in h[-50:]) and rr["fp_stop"] is None \
                                and rr["carrier_down"] is None:
                            xs = [x[0] for x in h[-50:]]     # the referee's rule: < 0.15 m beyond where the
                            if max(xs) - xs[0] < 0.15:          # last second started, in contact all along
                                rr["fp_stop"] = round(el, 2)
                        if rr["k_contact"] is not None and k - rr["k_contact"] == 50:
                            rr["prog1s"] = round(float(pa[0]) - rr["x_contact"], 2)
                    if k == nk - 1:
                        rr["down_end"] = [x for x in (a, b) if w.fallen[x] is not None or w.injured[x]]
                        rr["touch_end"] = (a, b) in tch
                        rr["phases"] = "".join(sorted(self.state.get(b, {}).get("phases", set())))
            ms += self._advance(nk, each)
            rows.extend(res.values())

        def frac(sel, key):
            return sum(1 for r in sel if r[key] not in (None, False, []))
        out = self._head(ms, "tackle", opt, len(rows))
        for nm, sel in (("all", rows), ("head_on", [r for r in rows if r["kind"] == "head_on"]),
                        ("side", [r for r in rows if r["kind"] == "side"]),
                        ("chase", [r for r in rows if r["kind"] == "chase"])):
            n = max(len(sel), 1)
            pr = [r["prog1s"] for r in sel if "prog1s" in r]
            out[nm] = dict(n=len(sel), contact=frac(sel, "contact") / n, carrier_down=frac(sel, "carrier_down") / n,
                           carrier_fall=frac(sel, "carrier_fall") / n, fp_stop=frac(sel, "fp_stop") / n,
                           down_or_stopped=sum(1 for r in sel if r["carrier_down"] is not None
                                               or r["fp_stop"] is not None) / n,
                           tackler_down=frac(sel, "tackler_down") / n, tackler_fall=frac(sel, "tackler_fall") / n,
                           still_down_end=sum(len(r["down_end"]) for r in sel) / (2 * n),
                           pile_end=sum(1 for r in sel if len(r["down_end"]) == 2 and r["touch_end"]) / n,
                           carrier_gain_1s_after_contact_m=float(np.median(pr)) if pr else None)
        return out, rows

    def block(self, ntr, opt):
        w, d, N = self.w, self.d, self.N
        rows, ms = [], []
        for tr in range(ntr):
            self.t0 = w.k
            self.ctl.clear()
            self.state.clear()
            for j in range(N):
                x0, y0 = self.slots[j]
                a, b = self.A[j], self.B[j]
                w.place(a, x0 - 0.7, y0, 0.0)
                w.place(b, x0 + 0.7, y0 + self.rng.uniform(-0.25, 0.25), math.pi)
                for r in (a, b):
                    self.reset_skills(r)
                    self.ctl[r] = self.blocker(opt)
                self.target[a], self.target[b] = b, a
                self.state[a], self.state[b] = dict(bv=1.0), dict(bv=0.5 if tr % 2 else 1.0)
            fell = set()
            x0s = {a: float(w.rob[a].xy(d)[0]) for a in self.A[:N]}
            ms += self._advance(int(round(10.0 / self.F.CONTROL_DT)),
                                lambda k: fell.update(r for r in self.A[:N] + self.B[:N] if w.fallen[r] is not None))
            for j in range(N):
                a, b = self.A[j], self.B[j]
                rows.append(dict(a_fell=a in fell, b_fell=b in fell, weak_b=tr % 2 == 1,
                                 a_dx=round(float(w.rob[a].xy(d)[0]) - x0s[a], 2),
                                 down_end=[x for x in (a, b) if w.fallen[x] is not None]))
        out = self._head(ms, "block", opt, len(rows))
        out.update(fall_rate=sum(r["a_fell"] + r["b_fell"] for r in rows) / (2 * len(rows)),
                   still_down_end=sum(len(r["down_end"]) for r in rows) / (2 * len(rows)),
                   a_push_m_even=float(np.median([r["a_dx"] for r in rows if not r["weak_b"]])),
                   a_push_m_vs_half=float(np.median([r["a_dx"] for r in rows if r["weak_b"]])))
        return out, rows

    def _lay(self, name, x, y, z, roll, pitch, yaw):
        w, d = self.w, self.d
        w.place(name, x, y, 0.0)
        rb = w.rob[name]
        cr, sr, cp, sp, cy, sy = (math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2),
                                  math.cos(yaw / 2), math.sin(yaw / 2))
        d.qpos[rb.rq:rb.rq + 3] = [x, y, z]
        d.qpos[rb.rq + 3:rb.rq + 7] = [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                                       cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]

    def pile(self, ntr, opt):
        w, N, h = self.w, self.N, math.pi / 2
        rows, ms = [], []
        self.ctl.clear()
        for tr in range(ntr):
            trip = []
            for j in range(N):
                x0, y0 = self.slots[j]
                a, b = self.A[j], self.B[j]
                kind = (tr + j) % 4
                yaw = self.rng.uniform(-math.pi, math.pi)
                if kind == 0:
                    self._lay(a, x0, y0, 0.15, 0.0, -h, yaw)
                    self._lay(b, x0, y0, 0.45, 0.0, h, yaw + h)
                elif kind == 1:
                    self._lay(a, x0, y0, 0.15, 0.0, h, yaw)
                    self._lay(b, x0, y0, 0.45, 0.0, -h, yaw + h)
                elif kind == 2:
                    self._lay(a, x0, y0, 0.15, h, 0.0, yaw)
                    sep = opt.get("SEP", 0.32)
                    self._lay(b, x0 + sep * math.cos(yaw + h), y0 + sep * math.sin(yaw + h), 0.15, h, 0.0, yaw)
                else:
                    self._lay(a, x0, y0, 0.15, 0.0, -h, yaw)
                    self._lay(b, x0, y0, 0.45, 0.0, h, yaw)
                self.reset_skills(a)
                self.reset_skills(b)
                trip.append((a, b, kind))
            up = {r: None for a, b, _ in trip for r in (a, b)}
            down0 = {r: None for r in up}

            def each(k):
                for r in up:
                    if w.fallen[r] is not None and down0[r] is None:
                        down0[r] = k
                    if down0[r] is not None and up[r] is None and w.fallen[r] is None and not w.injured[r]:
                        up[r] = round((k - down0[r]) * self.F.CONTROL_DT, 2)
            ms += self._advance(int(round(20.0 / self.F.CONTROL_DT)), each)
            rows += [dict(kind=kind, under_up=up[a], top_up=up[b]) for a, b, kind in trip]
        out = self._head(ms, "pile", opt, len(rows))
        for kind in range(4):
            sel = [r for r in rows if r["kind"] == kind]
            ups = [x for r in sel for x in (r["under_up"], r["top_up"])]
            n = max(len(ups), 1)
            out[f"kind{kind}"] = dict(robots=len(ups), up10=sum(1 for x in ups if x is not None and x <= 10) / n,
                                      up20=sum(1 for x in ups if x is not None) / n,
                                      under_up10=sum(1 for r in sel
                                                     if r["under_up"] is not None and r["under_up"] <= 10)
                                      / max(len(sel), 1))
        ups = [x for r in rows for x in (r["under_up"], r["top_up"])]
        out["all"] = dict(robots=len(ups), up10=sum(1 for x in ups if x is not None and x <= 10) / max(len(ups), 1),
                          up20=sum(1 for x in ups if x is not None) / max(len(ups), 1))
        return out, rows

    def _head(self, ms, scen, opt, n):
        ts = np.array(ms) if ms else np.zeros(1)
        return dict(scen=scen, opt=opt, P=dict(self.AS.P), pairs=n, team_size=self.N,
                    loco=os.path.basename(getattr(self.SK[self.R[0]]["loco"], "path", "?")),
                    getup=os.path.basename(getattr(self.SK[self.R[0]].get("getup"), "path", "?")),
                    step_ms_mean=round(float(ts.mean()), 2), step_ms_p99=round(float(np.percentile(ts, 99)), 2),
                    skill_us={k: round(v[0] / max(v[1], 1) * 1e6, 1) for k, v in self.cost.items()})


def _run(scen, n, **opt):
    if os.environ.get("AMFOOTBALL_TEAM_SIZE") and "af_scene" not in sys.modules:
        import afconst                       # until afconst reads the variable itself (WS1)
        afconst.TEAM_SIZE = int(os.environ["AMFOOTBALL_TEAM_SIZE"])
    o = dict(OPT0)
    o.update(opt)
    b = Bench(seed=o["SEED"])
    b.extrap = bool(int(o.get("EXTRAP", 0)))
    return getattr(b, scen)(int(n), o)


def tackle_trials(n=4, **opt):
    return _run("tackle", n, **opt)[0]


def block_trials(n=4, **opt):
    return _run("block", n, **opt)[0]


def pile_trials(n=2, **opt):
    return _run("pile", n, **opt)[0]


def main(argv):
    scen, n = argv[0], int(argv[1])
    opt = {}
    for kv in argv[2:]:
        k, v = kv.split("=", 1)
        opt[k] = type(OPT0[k])(v) if k in OPT0 and not isinstance(OPT0[k], str) else v
    out, rows = _run(scen, n, **opt)
    if os.environ.get("ROWS"):
        out["rows"] = rows
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1:])
