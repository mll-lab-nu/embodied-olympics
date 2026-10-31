"""tennis_g1's practice partner (sport.toml [devworld.practice_player]): a scripted G1 player of its own, a black box in its own
container (core/practice_player.py). Not the official opponent (the trained controllers of trained/ at levels 1-3) and not the
reference player: a different implementation (a planner with a few calibrated numbers, no learned policy), and it plays
through the player's interface only: its robot's state and the two cameras' images of its observation (no ball state),
the joint layer's acts (joints / walk / toss) with the match's act timing.

How it plays (its own frame; practice_player/partner.json holds every number):
  serve    the drop serve (D13): at the serve's opening the waist and right arm go to the set pose; once its pelvis is
           still, the toss device drops the ball from rest (height 0) beside its right hip behind the baseline; on its
           next call it plans the stroke for the drop's bounce (the published ball physics: practice_player/flight.py), the ball
           met at the top of its bounce and sent cross-court into the service court, as one of two kinds drawn per
           serve from its seed (serve.kinds: flat or lob, 50/50): flat = the slowest ball that clears the net by
           serve.clear (about 9 m/s at 32 degrees, its top under 2 m); lob = a high ball at the half's elevation
           (serve.lob, modelled on the official levels' drop serve: about 9.5-10.3 m/s at 57-62 degrees, its top
           about 3.7 m from the right half and 4.5 m from the left, a steep high bounce; the strings' friction gives
           it backspin, and from the right half a brush across the face (serve.lob.brush) adds the spin that carries
           it wide after the bounce), struck with the waist's roll and pitch held (no lean); the stroke's contact
           point and aimed velocity carry corrections calibrated in the practice world (practice_player/partner.json
           serve.cal.<half>, serve.lob.cal.<half>)
  return   the ball found in both cameras' frames (practice_player/eyes.py), its flight fitted since the opponent's hit or the
           bounce on its side; the contact on the ball's way down after the bounce at a reachable height; it walks
           (the walker, FALCON) to the stance that puts the contact beside its right hip, stops, and strokes the ball
           towards a spot of the opponent's court (a different spot each time, from its seed)
  between  back to its spot on the centre line, the racket to the ready pose
The stroke (practice_player/body.py): the contact pose by inverse kinematics on its own model of the robot (practice_player/g1_kin.xml), the
racket velocity from the impact law, a joints command for the waist and the right arm from rest to the contact and a
follow-through, the PD targets offset by its own inverse dynamics; the legs stay on the walker.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

import body as BD
import eyes as EY
import flight as FL

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.01


def rot(xy, a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([c * xy[0] - s_ * xy[1], s_ * xy[0] + c * xy[1]])


def rot3(v, a):
    return np.r_[rot(v[:2], a), v[2]]


def load_params() -> dict:
    with open(os.path.join(HERE, "partner.json")) as f:
        return json.load(f)


class Partner:
    every_s = 0.05

    def __init__(self, spec: dict, seat: str, seed: int = 0, params: dict | None = None):
        self.spec, self.seat = spec, seat
        self.P = params or load_params()
        self.F = FL.Flight(spec)
        self.E = EY.Eyes(spec)
        self.track = EY.Track(self.F)
        self.B = BD.Body(spec.get("joints"))
        iface = spec.get("interface") or {}
        self.vlim = np.asarray(iface.get("speed_rad_s") or [20.0] * 29, float)
        self.r = float(spec["ball"]["radius_m"])
        self.e = float(spec["racket"]["e_strings"])
        self.mb = float(spec["ball"]["mass_kg"])
        self.ready = np.asarray(spec.get("ready_pose") or np.zeros(29), float)
        act = spec.get("action") or spec.get("timing") or {}     # the act's effect delay D (+ L) of the seat's /spec
        self.D = int(act.get("layer_delay_steps", 0) or 0)     # its act's effect: L steps after its receipt (core 0.5.0)
        self.cx, self.cy = self.F.cx, self.F.cy
        self.rng = np.random.default_rng(int(seed) + 7919)
        self.serve_rng = np.random.default_rng(int(seed) + 104729)   # the serve's kind (its own stream: the returns'
        self.serve_kinds: dict = {}                                    # targets stay as they were)
        self.point = None
        self.stats = {"acts": 0, "serves": 0, "tosses": 0, "strokes": 0, "no_contact": 0, "ik_fail": 0, "seen": 0}
        self.cost: list = []
        self.dbg = None                  # a list: the return's decisions (development)
        self._new_point()

    # ------------------------------------------------------------------ the point's memory
    def _new_point(self):
        self.set_k = None            # the set pose sent (step), per serve
        self.toss_key = None         # (serve_no, open) the toss was sent for
        self.serve_key = None        # the serve whose stroke was sent
        self.busy_until = -1         # a stroke's rows end at this step
        self.ball_key = None         # the incoming ball the current plan is for
        self.plan = None             # (the ball, the contact step) it goes for
        self.walk_cmd = None
        self.home_sent = None
        self.arm_key = None
        self.fail = None
        self.track.reset(None)

    # ------------------------------------------------------------------ the act
    def act(self, view):
        t0 = time.perf_counter()
        try:
            out = self._act(view)
        finally:
            self.cost.append(time.perf_counter() - t0)
            if len(self.cost) > 2000:
                self.cost = self.cost[-1000:]
        if out is not None:
            self.stats["acts"] += 1
            if self.dbg is not None:
                self.dbg.append({"act": out["type"], "v": out.get("v"), "walk": out.get("walk"),
                                 "rows": len(out["q"]) if out["type"] == "joints" else None})
        return out

    def _act(self, view):
        st = view.get("state") or {}
        ob = view.get("observation") or {}
        if st.get("world") not in (None, "running") or st.get("step") is None or "q" not in st:
            return None
        k = int(st["step"])
        if st.get("point") != self.point:
            self.point = st.get("point")
            self._new_point()
        rob = st.get("robot") or {}
        if rob.get("fallen") or rob.get("reflex"):
            return None
        incoming = st.get("ball_state") == "coming to you" and bool(st.get("ball_in_play"))
        if incoming:
            self._see(st, ob, k)
        if k < self.busy_until:
            return None
        sv = st.get("serve") or {}
        if st.get("you_serve") and st.get("ball") == "serve" and sv.get("phase") in ("waiting", "open", "tossed"):
            return self._serve(st, sv, k)
        if incoming and sv.get("phase") != "tossed":     # (the opponent's drop before its strike: keep the spot)
            return self._receive(st, k)
        return self._recover(st, k)

    # ------------------------------------------------------------------ the robot
    @staticmethod
    def _pose(st):
        return (np.asarray(st["pelvis"]["pos"], float), np.asarray(st["imu"]["quat"], float),
                np.asarray(st["q"], float), np.asarray(st.get("q_target") or st["q"], float))

    def _walk(self, st, goal, yaw_goal=math.pi / 2):
        """The walker's velocity command (its own body frame: forward, left, turn) towards goal (own frame), or a
        stop; nothing when the same command is already in force."""
        W = self.P["walk"]
        if goal is None:
            cmd = [0.0, 0.0, 0.0]
        else:
            pel = np.asarray(st["pelvis"]["pos"], float)
            yaw = float(st["pelvis"]["yaw"])
            e = np.asarray(goal, float)[:2] - pel[:2]
            c, s = math.cos(yaw), math.sin(yaw)
            fwd, left = e[0] * c + e[1] * s, -e[0] * s + e[1] * c
            vx = W["gain"] * fwd if abs(fwd) > W["dead"] else 0.0
            vy = W["gain"] * left if abs(left) > W["dead"] else 0.0
            f = max(abs(vx) / W["vx"], abs(vy) / W["vy"], 1.0)   # one scale for both: the direction is kept
            vx, vy = float(vx / f), float(vy / f)
            sp = math.hypot(vx, vy)
            if 0.0 < sp < W["min"]:
                vx, vy = vx * W["min"] / sp, vy * W["min"] / sp
            dyaw = (yaw_goal - yaw + math.pi) % (2 * math.pi) - math.pi
            wz = float(np.clip(1.5 * dyaw, -0.8, 0.8)) if abs(dyaw) > 0.08 else 0.0
            if 0.0 < abs(wz) < W["min"]:
                wz = math.copysign(W["min"], wz)
            cmd = [round(vx, 3), round(vy, 3), round(wz, 3)]
        legs_walk = (st.get("owners") or {}).get("legs") == "walk"
        if cmd == self.walk_cmd and legs_walk:
            return None
        self.walk_cmd = cmd
        return {"type": "walk", "v": cmd}

    def _upper_to(self, st, q17, n=50):
        """A joints command moving the waist and the arms to q17 (min-jerk, n rows), the legs left to the walker."""
        tgt = np.asarray(st.get("q_target") or st["q"], float)[12:29]
        rows = [BD.min_jerk(tgt, np.asarray(q17, float), (i + 1) / n) for i in range(n)]
        return {"type": "joints", "q": [[round(float(x), 5) for x in r] for r in rows],
                "kp": BD.KP17.tolist(), "kd": BD.KD17.tolist()}

    # ------------------------------------------------------------------ the serve
    def _serve_kind(self, key) -> str:
        """flat or lob for the serve `key` (point, serve number), drawn once per serve from the partner's seed with
        the weights serve.kinds (default: flat only)."""
        if key not in self.serve_kinds:
            w = self.P["serve"].get("kinds") or {"flat": 1.0}
            names = sorted(w)
            p = np.array([max(float(w[n]), 0.0) for n in names])
            self.serve_kinds[key] = names[int(self.serve_rng.choice(len(names), p=p / p.sum()))]
        return self.serve_kinds[key]

    def _serve(self, st, sv, k):
        S = self.P["serve"]
        half = sv.get("half", "right")
        key = (st.get("point"), sv.get("serve_no"))
        ph = sv.get("phase")
        if ph == "waiting":
            return None
        kind = self._serve_kind(key)
        if ph == "tossed":
            toss = sv.get("toss")
            if toss is None or self.serve_key == key:
                return None
            self.serve_key = key
            return self._serve_stroke(st, toss, half, k, kind)
        # open: turned to the half's serving direction, the set pose, then (still) the toss
        yaw_goal = math.pi / 2 + float(S["turn"][half]) * (1.0 - float(S.get("turn_waist", 0.0)))
        yaw = float(st["pelvis"]["yaw"])
        dyaw = (yaw_goal - yaw + math.pi) % (2 * math.pi) - math.pi
        if (self.set_k is None or self.set_k[0] != key) and abs(dyaw) > S["turn_tol"] and \
                float(sv.get("deadline_in_s") or 8.0) > 4.0:
            wz = float(np.clip(1.2 * dyaw, -0.6, 0.6))
            if abs(wz) < 0.25:
                wz = math.copysign(0.25, wz)
            cmd = [0.0, 0.0, round(wz, 3)]
            if cmd == self.walk_cmd:
                return None
            self.walk_cmd = cmd
            return {"type": "walk", "v": cmd}
        if self.walk_cmd and any(self.walk_cmd) and (self.set_k is None or self.set_k[0] != key):
            self.walk_cmd = [0.0, 0.0, 0.0]
            return {"type": "walk", "v": [0.0, 0.0, 0.0]}
        if self.set_k is None or self.set_k[0] != key:
            q = np.asarray(st.get("q_target") or st["q"], float).copy()
            q[[12, 13, 14] + BD.RARM] = S["set"]
            q[12] += float(S["turn"][half]) * float(S.get("turn_waist", 0.0))    # the torso turned to the half's aim
            self.set_k = (key, k)
            self.walk_cmd = None
            return self._upper_to(st, q[12:29], 50)
        if k < self.set_k[1] + S["settle_steps"]:
            return None
        vel = np.asarray(st["pelvis"]["vel"], float)
        if math.hypot(vel[0], vel[1]) > S["still_m_s"] and float(sv.get("deadline_in_s") or 8.0) > 2.0:
            return None
        pel = np.asarray(st["pelvis"]["pos"], float)
        y_max = -self.cy - self.r - 0.012
        off = rot(S["drop"][:2], yaw - math.pi / 2)        # the drop beside its right hip, in its body's frame
        pos = [round(float(pel[0] + off[0]), 4), round(float(min(pel[1] + off[1], y_max)), 4), float(S["drop"][2])]
        self.toss_key = key
        self.stats["tosses"] += 1
        return {"type": "toss", "pos": pos, "height": 0.0}

    def _serve_stroke(self, st, toss, half, k, kind="flat"):
        S = self.P["serve"]
        K = S["lob"] if kind == "lob" else S          # the lob's own aim, calibration and stroke (serve.lob)
        tw = float(S["turn"][half]) * float(S.get("turn_waist", 0.0))
        a = float(st["pelvis"]["yaw"]) - math.pi / 2 + tw  # the body's turn: the calibration is in its frame
        cal = {k_: rot3(K["cal"][half][k_], a) for k_ in ("dc", "dv")}
        seed = list(K.get("set", S["set"]))
        seed[0] += tw
        pos = np.asarray(toss["pos"], float)
        k_rel = int(toss["projected_at_step"])
        T, Pb, Vb, bnc, _ = self.F.roll(pos, (0.0, 0.0, 0.0), None, t_max=2.0, stop_bounces=2)
        if not bnc:
            return None
        i_b = int(round(bnc[0][0] / FL.H))
        i_c = i_b + int(np.argmax(Pb[i_b:, 2])) + int(S.get("after_peak_ms", 0))
        i_c = min(i_c, len(T) - 1)
        p_b, v_in = Pb[i_c], Vb[i_c]
        sgn = 1.0 if half == "right" else -1.0
        tg = K["target"][half]
        target = (-sgn * tg[0], tg[1])
        els = K.get("els_deg", (5.0, 60.0))              # flat: the slowest ball over 5-60 degrees; lob: its elevation
        els = tuple(els[half] if isinstance(els, dict) else els)
        v_want = self.F.aim(p_b, target, els=els, clear_min=K["clear"])
        if v_want is None:
            return None
        k_c = k_rel + int(round(T[i_c] / DT))
        self.stats["serves"] += 1
        self.stats[f"serves_{kind}"] = self.stats.get(f"serves_{kind}", 0) + 1
        if self.dbg is not None:
            self.dbg.append({"serve": half, "kind": kind, "k": k, "yaw": round(float(st["pelvis"]["yaw"]), 3),
                             "pel": np.round(st["pelvis"]["pos"], 3).tolist(), "toss": np.round(pos, 3).tolist(),
                             "p_b": np.round(p_b, 3).tolist(), "v_want": np.round(v_want, 2).tolist(), "k_c": k_c})
        sp = K.get("stroke", S["stroke"])
        if K.get("brush"):                                # the lob's brush across the face (its spin), per half
            sp = dict(sp, brush=K["brush"][half])
        return self._stroke(st, k, p_b, v_in, v_want, k_c, cal, sp, seed)

    # ------------------------------------------------------------------ the stroke (serve and return)
    def _stroke(self, st, k, p_b, v_in, v_want, k_c, cal, sp, q_seed):
        """The stroke command meeting the ball (centre p_b, velocity v_in) at step k_c and sending it with v_want,
        corrected by cal {dc, dv} (calibrated in the practice world); None if it cannot."""
        pel, quat, q, tgt = self._pose(st)
        v_out = np.asarray(v_want, float) + np.asarray(cal["dv"], float)
        d = v_out - np.asarray(v_in, float)
        n = d / max(np.linalg.norm(d), 1e-9)
        m_eff = self.B.effective_mass(pel, quat, q, n)
        mr = self.mb / m_eff
        eA = max(0.0, (self.e - mr) / (1 + mr))
        vin_n = float(np.asarray(v_in) @ n)
        vr_n = (float(v_out @ n) + eA * vin_n) / (1 + eA)
        v_r = vr_n * n
        br = sp.get("brush")
        if br:                    # the racket also moves across its face (m/s: up the face, to the face's side): the
            t1 = np.array([0.0, 0.0, 1.0]) - n[2] * n     # strings' friction spins the ball (the world's impact law)
            t1 = t1 / max(float(np.linalg.norm(t1)), 1e-9)
            v_r = v_r + float(br[0]) * t1 + float(br[1]) * np.cross(n, t1)
        c = np.asarray(p_b, float) - n * self.r + np.asarray(cal["dc"], float)
        vel = np.asarray(st["pelvis"]["vel"], float)
        coast = np.array([vel[0], vel[1], 0.0]) * float(sp.get("coast_s", 0.0))   # the walker stops within ~0.4 s
        pel_p = pel + coast + np.asarray(sp.get("dpel", [0.0, 0.0, 0.0]), float)
        quat_p = BD.quat_yaw(quat, float(sp.get("dyaw", 0.0)))
        qn = q.copy()
        qn[[12, 13, 14] + BD.RARM] = q_seed
        q_c, err, ang = self.B.ik(pel_p, quat_p, qn, c, n, iters=150,
                                  sw=BD.SW_FULL if sp.get("waist", False) else BD.SW_YAW)
        if err > 0.04 or ang > 10.0:
            self.stats["ik_fail"] += 1
            self.fail = {"k": k, "rel": np.round(c - pel, 3).tolist(), "n": np.round(n, 2).tolist(),
                         "err": round(err, 3), "ang": round(ang, 1), "v_in": np.round(v_in, 2).tolist()}
            return None
        n_c = int(k_c - (k + self.D))                  # rows start at the act's effect step (r + L)
        cmd, info = BD.stroke(self.B, pel_p, quat_p, q, tgt, c, n, v_r, n_c, t_swing=sp["t_swing"],
                              t_follow=sp["t_follow"], vlim=self.vlim, q_contact=q_c, lead=int(sp.get("lead", 0)))
        if cmd is None:
            return None
        cmd["walk"] = [0.0, 0.0, 0.0]                  # the walker stands through the stroke
        self.walk_cmd = [0.0, 0.0, 0.0]
        self.busy_until = k + self.D + len(cmd["q"])
        self.stats["strokes"] += 1
        self.last = {"k": k, "k_c": int(k_c), "p_b": np.round(p_b, 4).tolist(), "v_want": np.round(v_want, 3).tolist(),
                     "c_want": np.round(np.asarray(p_b, float) - n * self.r, 4).tolist(), "n_c": n_c,
                     "pel_vel": np.round(st["pelvis"]["vel"], 2).tolist()}
        return cmd

    # ------------------------------------------------------------------ the return
    def _see(self, st, ob, k):
        played = k - int(round(float(st.get("t_since_played") or 0.0) / DT))
        k0 = played
        for h in st.get("heard") or []:
            if h.get("event") == "bounce on your side":
                k0 = max(k0, played + int(round(float(h["t"]) / DT)))
        found = self.E.see(ob)
        self.stats["seen"] += len(found)
        self.track.add(found, k0)
        self.ball_key = (st.get("point"), played)

    def _receive(self, st, k):
        R = self.P["return"]
        fit = self.track.fit()
        if fit is None:
            return self._ready_arm(st) or self._walk(st, self._home(st))
        k_s, p, v = fit
        bounced = any(h.get("event") == "bounce on your side" for h in st.get("heard") or [])
        T, Pb, Vb, bnc, net = self.F.roll(p, v, None, t_max=3.0, stop_bounces=2 if not bounced else 1)
        if net:
            return self._walk(st, None)
        own_b = [b for b in bnc if b[2] < 0.0]
        if not bounced and not own_b:
            return self._walk(st, None)
        i0 = 0 if bounced else int(round(own_b[0][0] / FL.H))
        i1 = len(T) - 1
        if not bounced and len(own_b) > 1:
            i1 = int(round(own_b[1][0] / FL.H))
        pel = np.asarray(st["pelvis"]["pos"], float)
        vel = np.asarray(st["pelvis"]["vel"], float)
        ts = self.P["return_stroke"]["t_swing"]
        lead = int(round((ts + R["t_trigger"]) / DT))
        cands = []
        for i in range(i0 + 20, i1, 5):
            z = Pb[i][2]
            if not (R["z"][0] <= z <= R["z"][1]) or Vb[i][2] > R["vz_max"] or Pb[i][1] > -0.8:
                continue
            cands.append((k_s + int(round(T[i] / DT)), i))
        if self.dbg is not None:
            zs = Pb[i0:i1 + 1:20, 2]
            self.dbg.append({"k": k, "fit": [k_s, np.round(p, 2).tolist(), np.round(v, 2).tolist()], "bounced": bounced,
                             "pel": np.round(pel[:2], 2).tolist(), "cands": len(cands),
                             "first": None if not cands else [cands[0][0] - k, np.round(Pb[cands[0][1]], 2).tolist()],
                             "zmax_after": round(float(zs.max()), 2) if len(zs) else None, "i0": i0, "i1": i1})
        if not cands:
            self.stats["no_contact"] += 1
            return self._walk(st, self._home(st))
        # the contact it goes for: the earliest whose stance it can walk to in time, else the one it comes nearest to
        best = None
        for kc, i in cands:
            if kc - k < lead - 3:
                continue
            stance, _ = self._stance(Pb[i], pel)
            d = np.abs(stance - pel[:2])
            t_walk = d[0] / R["walk_v"][1] + d[1] / R["walk_v"][0]
            slack = (kc - k) * DT - (t_walk + R["t_stop"] + ts + R["t_trigger"])
            if best is None or (slack >= 0 > best[0]) or (best[0] < 0 and slack > best[0]):
                best = (slack, kc, i, stance)
            if slack >= 0:
                break
        if best is None:
            return self._walk(st, None)
        slack, kc, i, stance = best
        if self.plan is not None and self.plan[0] == self.ball_key and abs(self.plan[1] - kc) > 15 and \
                self.plan[1] - k >= lead - 3:
            kc_old = self.plan[1]                   # keep the committed contact unless it is gone
            near = [(abs(kc2 - kc_old), kc2, i2) for kc2, i2 in cands if abs(kc2 - kc_old) <= 10]
            if near:
                _, kc, i = min(near)
                stance, _ = self._stance(Pb[i], pel)
        self.plan = (self.ball_key, kc)
        pel_c = pel[:2] + vel[:2] * R["t_coast"]
        slow = math.hypot(vel[0], vel[1]) < R["v_stroke"]
        if kc - k <= lead + 8 and (slow or kc - k <= lead + 2):
            tries = []
            for kc2, j in cands:
                if abs(kc2 - kc) <= 12 and kc2 - k >= lead - 3:
                    st_j, band = self._stance(Pb[j], pel_c)
                    tries.append((float(np.linalg.norm(st_j - pel_c)), kc2, j, band))
            for dist, k_c, j, band in sorted(tries)[:4]:
                if dist > R["reach"]:
                    break
                tx = float(self.rng.uniform(*R["target_x"]))
                ty = float(self.rng.uniform(*R["target_y"]))
                v_want = self.F.aim(Pb[j], (tx, ty), els=(5.0, 60.0), clear_min=R["clear"])
                if v_want is None:
                    continue
                seed = R["seed"] if band == "fh" else R["seed_bh"]
                cmd = self._stroke(st, k, Pb[j], Vb[j], v_want, k_c, R["cal"], self.P["return_stroke"], seed)
                if cmd is not None:
                    return cmd
        if kc - k <= lead + int(round(R["t_stop"] / DT)):
            return self._walk(st, None)            # stand still before the stroke
        return self._ready_arm(st) or self._walk(st, stance)

    def _stance(self, p_ball, pel):
        """(the pelvis position nearest pel that puts the ball in a contact band, the band): the forehand band
        beside its right hip, the backhand band beside its left (partner.json return.bands: lateral and forward
        ranges of the ball from the pelvis)."""
        best = None
        for name, b in self.P["return"]["bands"].items():
            sx = min(max(pel[0], p_ball[0] - b["x"][1]), p_ball[0] - b["x"][0])
            sy = min(max(pel[1], p_ball[1] - b["y"][1]), p_ball[1] - b["y"][0])
            stance = np.array([sx, sy])
            cost = float(np.linalg.norm(stance - pel[:2])) + float(b.get("bias", 0.0))
            if best is None or cost < best[0]:
                best = (cost, stance, name)
        return best[1], best[2]

    def _ready_arm(self, st):
        """The waist and right arm to the set pose (the stroke's start) once per ball."""
        key = (st.get("point"), st.get("t_since_played") is not None and self.ball_key)
        if self.arm_key == key:
            return None
        self.arm_key = key
        q = np.asarray(st.get("q_target") or st["q"], float).copy()
        q[[12, 13, 14] + BD.RARM] = self.P["return"]["seed"]
        return self._upper_to(st, q[12:29], 30)

    def _home(self, st):
        H = self.P["home"]
        return np.array([H["x"], -self.cy + H["back"]])

    # ------------------------------------------------------------------ between the shots
    def _recover(self, st, k):
        H = self.P["home"]
        q_t = np.asarray(st.get("q_target") or st["q"], float)
        if self.home_sent != st.get("point") or np.max(np.abs(q_t[12:29] - self.ready[12:29])) > 0.05:
            if np.max(np.abs(q_t[12:29] - self.ready[12:29])) > 0.05:
                self.home_sent = st.get("point")
                return self._upper_to(st, self.ready[12:29], 60)
        sv = st.get("serve") or {}
        if st.get("ball_in_play") or sv.get("phase") in ("waiting", "open", "tossed"):
            if st.get("ball") == "serve" and not st.get("you_serve"):
                sgn = 1.0 if sv.get("half", "right") == "right" else -1.0
                goal = np.array([sgn * H["receive_x"], -self.cy + H["receive_back"]])
            elif st.get("ball") == "serve":
                goal = np.asarray(sv.get("spot") or st["pelvis"]["pos"][:2], float)
            else:
                goal = self._home(st)
            return self._walk(st, goal)
        return self._walk(st, None)
