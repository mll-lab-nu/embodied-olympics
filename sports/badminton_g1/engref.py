"""badminton_g1's x1 Engineer reference program (G1ENG 10-31): the joint layer with nothing given, at real time. It walks
to the shuttle on the platform's trained walking policy (walker_g1.py, rl/g1_walk.npz: trained on the official GPU
twin, the platform's weights, never in a player seat) and hits it with the joint reference's canned forehand
(builtin_players.CANNED, scheduled to the step by canned_rows). sport.toml [modes.low] oracle_class.

  perception  (Eye, its own process over HTTP) each camera frame: the orange cork in both head-camera tiles -> rays;
              a flight (drag model) fitted to the rays of the shot under way (the last FIT_N frames, Gauss-Newton,
              warm-started); the prediction to the floor -> the contact: the first point on its half where it falls
              through the canned stroke's contact height (HIT_TABLE[77], 1.10 m) at least MIN_LEAD_S ahead; the
              pelvis target = contact - HIT_REL; shots predicted to land out are let go
  legs        (control loop, every 2 control steps = 20 ms) the walking policy on the seat's own state: the command
              from a position controller towards the target (facing the net), home after its own shot
  stroke      the canned forehand's arm rows sent with the legs' rows once the contact is CANNED_CONTACT_ROW + SEND
              steps ahead (hold rows before it); re-timed while the arm still holds
  serve       before the serve is delivered both robots' feet must stay put (Law 9.1.4, 3 cm): a stiff stand on the
              legs (builtin_players.stand_plan, no walking), the toss high above the contact, the canned stroke timed
              to the toss's effect step (as builtin_players.Reference at the joint layer); the walker afterwards
  falls       nothing (no get-up): it waits for the next placement

play(c) is the x1 HTTP loop (core/client.py main calls it): one observe per 2 control steps (the state now and the
frame of k - L), the frame to the perception process, the decision, one act (not waited for): about 100 requests per
second, within the seat's budget (/spec request_limits, 135 at 10 ms). In process (diag/engdrill.py) see() and
decide() are called directly.
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

import builtin_players as BP
import walker_g1 as WK

DT = 0.01
GRAV = BP.GRAV
K_DRAG = BP.K_DRAG
ROW = BP.CANNED_CONTACT_ROW                      # 77: the canned stroke's contact row
HIT_REL = np.asarray(BP.HIT_TABLE[ROW], float)   # the head at contact relative to the pelvis (x, y) and its height
ZC = float(HIT_REL[2])
DEBUG = os.environ.get("ENGREF_DEBUG") == "1"


def _pct(xs):
    xs = [float(x) for x in xs]
    if not xs:
        return None
    a = np.asarray(xs)
    return {"n": len(xs), "p50": round(float(np.percentile(a, 50)), 4), "p99": round(float(np.percentile(a, 99)), 4),
            "max": round(float(a.max()), 4)}


# ---------------------------------------------------------------------------------------------- the flight fit
def _integrate(X, t_out, dt=0.002):
    """Batched flights: X (B, 6) = (p, v) at time 0 -> positions (B, len(t_out), 3) at the (sorted) times t_out."""
    p, v = X[:, :3].copy(), X[:, 3:].copy()
    out = np.empty((X.shape[0], len(t_out), 3))
    t, i, n = 0.0, 0, len(t_out)
    g = np.array([0.0, 0.0, -GRAV])
    while i < n and t_out[i] <= 1e-9:
        out[:, i] = p
        i += 1
    while i < n:
        s = np.sqrt((v * v).sum(1, keepdims=True))
        v = v + (g - K_DRAG * s * v) * dt
        p = p + v * dt
        t += dt
        while i < n and t_out[i] <= t + 1e-9:
            out[:, i] = p
            i += 1
    return out


class FlightFit:
    """Rays of the cork (frame time, origin, direction) -> (t0, p0, v0) under the documented flight (drag)."""

    FIT_N = 30                                   # frames in a fit (0.6 s at one frame per 20 ms)
    MIN_FRAMES, MIN_SPAN = 4, 0.06

    def __init__(self):
        self.frames = []                         # (t, [(o, d), ...])
        self.est = None                          # (t0, p0, v0, rms)

    def add(self, t, rays):
        if not rays or any(abs(t - f[0]) < 1e-6 for f in self.frames):
            return self.est
        self.frames.append((t, rays))
        self.frames.sort(key=lambda f: f[0])
        return self.solve()

    def solve(self):
        fr = self.frames[-self.FIT_N:]
        if len(fr) < self.MIN_FRAMES or fr[-1][0] - fr[0][0] < self.MIN_SPAN:
            return None
        t0 = fr[0][0]
        ts = np.array([t - t0 for t, rs in fr for _ in rs])
        O = np.array([o for _, rs in fr for o, _ in rs])
        D = np.array([d for _, rs in fr for _, d in rs])
        P = np.eye(3)[None] - D[:, :, None] * D[:, None, :]
        tu, inv = np.unique(np.round(ts, 6), return_inverse=True)
        if self.est is not None:                 # warm start: the last estimate carried to t0
            e0, p, v, _ = self.est
            x = np.r_[p, v]
            if t0 > e0:
                q = _integrate(x[None], np.array([t0 - e0]))[0, 0]
                q2 = _integrate(x[None], np.array([t0 - e0 + 0.01]))[0, 0]
                x = np.r_[q, (q2 - q) / 0.01]
        else:                                    # no drag, linear: P (p + v t + g t^2 / 2 - o) = 0
            A = np.concatenate([np.concatenate([P, ts[:, None, None] * P], 2)], 0).reshape(-1, 6)
            g = np.array([0.0, 0.0, -GRAV])
            B = np.einsum("nij,nj->ni", P, O - 0.5 * g * ts[:, None] ** 2).reshape(-1)
            x = np.linalg.lstsq(A, B, rcond=None)[0]
        eps = np.r_[np.full(3, 1e-3), np.full(3, 1e-3)]
        lam = 1e-3
        for _ in range(8):
            X = np.vstack([x, x + np.diag(eps)])
            Q = _integrate(X, tu)[:, inv]                                  # (7, nrays, 3)
            R = np.einsum("nij,bnj->bni", P, Q - O[None])                  # residuals
            r0 = R[0].reshape(-1)
            J = ((R[1:] - R[:1]).reshape(6, -1) / eps[:, None]).T
            H = J.T @ J
            dx = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -J.T @ r0)
            x = x + dx
            if np.abs(dx[:3]).max() < 1e-4 and np.abs(dx[3:]).max() < 1e-3:
                break
        Q = _integrate(x[None], tu)[0][inv]
        rms = float(np.sqrt(np.mean(np.einsum("nij,nj->ni", P, Q - O) ** 2) * 3))
        if not np.isfinite(rms) or not np.all(np.isfinite(x)):
            self.est = None
            return None
        self.est = (t0, x[:3], x[3:], rms)
        return self.est


def predict(p, v, t_max=3.0, dt=0.002, every=5):
    """[(t, p, v)] every `every` x dt of the flight until the floor."""
    out = []
    p, v = np.array(p, float), np.array(v, float)
    g = np.array([0.0, 0.0, -GRAV])
    t, n = 0.0, 0
    while t < t_max:
        if n % every == 0:
            out.append((t, p.copy(), v.copy()))
        if p[2] <= 0.0:
            break
        s = math.sqrt(float(v @ v))
        v = v + (g - K_DRAG * s * v) * dt
        p = p + v * dt
        t += dt
        n += 1
    return out


# ---------------------------------------------------------------------------------------------- perception
class Eye:
    """Frames -> the shot's contact plan {key, k_c, contact, target, land, in, rms, k_fit}."""

    MIN_LEAD_S = 0.15                            # a contact at least this far ahead of the newest frame's time + L
    MAX_RMS = 0.03

    def __init__(self, f_px, court):
        self.f = float(f_px)
        self.court = court
        self.key, self.fit, self.k_from = None, None, 0
        self.stats = {"perceive_s": [], "fit_s": []}

    def frame(self, k_frame, png_b64, cams, key, k_from, k_now):
        """One frame (its step, the PNG, its two camera poses) of the shot `key` (its frames from step k_from on);
        k_now: the world's step now. A plan or None."""
        t0 = time.perf_counter()
        if key != self.key:
            self.key, self.fit, self.k_from = key, FlightFit(), int(k_from)
        if key is None or k_frame < self.k_from or not png_b64:
            return None
        T = BP.tiles({"image_png_b64": png_b64})
        if T is None:
            return None
        rays = []
        for i, img in enumerate(T[0][:len(cams)]):
            uv = BP.detect(img)
            if uv is not None:
                rays.append(BP.ray(cams[i], uv, self.f))
        self.stats["perceive_s"].append(time.perf_counter() - t0)
        if not rays:
            return None
        t1 = time.perf_counter()
        est = self.fit.add(k_frame * DT, rays)
        self.stats["fit_s"].append(time.perf_counter() - t1)
        if est is None or est[3] > self.MAX_RMS:
            return None
        return self.plan(est, k_now)

    def plan(self, est, k_now):
        t0, p, v, rms = est
        c = self.court
        pts = predict(p, v, t_max=4.0)
        t_now = k_now * DT
        land = pts[-1][1]
        inside = abs(land[0]) <= c.X + 0.05 and -c.Y - 0.05 <= land[1] <= 0.0
        for t, q, qv in pts:
            ta = t0 + t
            if ta < t_now + self.MIN_LEAD_S or q[1] > -0.3 or qv[2] >= 0 or q[2] > ZC:
                continue
            k_c = int(round(ta / DT))
            return {"key": self.key, "k_c": k_c, "contact": q.round(4).tolist(),
                    "target": [round(float(q[0] - HIT_REL[0]), 4), round(float(q[1] - HIT_REL[1]), 4)],
                    "land": land.round(3).tolist(), "in": bool(inside), "rms": round(rms, 4), "k_fit": int(k_now)}
        return {"key": self.key, "k_c": None, "land": land.round(3).tolist(), "in": bool(inside), "rms": round(rms, 4),
                "k_fit": int(k_now)}


# ---------------------------------------------------------------------------------------------- the player
class EngReference:
    every_s = 0.02
    HOME = (-0.55, -1.45)                        # the pelvis between shots: the racket head over the court's middle
    V_FWD, V_BACK, V_SIDE, W_MAX = 1.0, 0.8, 0.7, 0.8
    K_POS, A_MAX = 3.0, 2.0                      # the position controller: gain (1/s), deceleration (m/s^2)
    DEAD = 0.03                                  # m: closer than this, stand still
    SEND = 3                                     # the stroke's rows go out once the contact is ROW + SEND steps ahead
    RETIME_STEPS, RETIME_DK = 12, 2              # re-time a sent stroke while within this many rows, by >= this many

    def __init__(self, spec, seat, seed=0, walker_path=None):
        self.spec = spec
        self.seat = seat
        cams = spec.get("cameras") or [{}]
        self.f = float(cams[0].get("focal_px", 0.5 * BP.TILE[1] / math.tan(math.radians(29.0))))
        self.court = BP.Court(spec.get("court") or {})
        self.walker = WK.Walker(walker_path or WK.DEFAULT)
        self.eye = Eye(self.f, self.court)
        self.rng = np.random.default_rng([int(seed), 7])
        self.placed, self.mode, self.k_walk = None, "stand", -10
        self.plan, self.swing, self.serving, self.target = None, None, None, None
        self.key = None
        self.stats = {"decide_s": [], "walk_steps": 0, "strokes": 0, "retimes": 0, "falls_seen": 0, "plans": 0,
                      "refused": 0, "late": 0, "serves": 0, "let_go": 0}

    def review(self, reply):
        return "engineer reference: walker + canned forehand", "same policy"

    # -------------------------------------------------------------- the shot under way
    @staticmethod
    def shot_key(st):
        """(point, step the shot under way was played) for a shuttle coming to us, else None."""
        if st.get("ball_state") != "coming to you" or st.get("t_since_played") is None:
            return None
        k = int(st.get("step", 0))
        return (st.get("point"), k - int(round(float(st["t_since_played"]) / DT))), k - int(round(
            float(st["t_since_played"]) / DT)) + 2

    def see(self, ob, st):
        """In process: a frame (observation with image_png_b64, view_steps, view_cameras) and the state now."""
        sk = self.shot_key(st)
        if sk is None or not ob.get("image_png_b64"):
            return None
        key, k_from = sk
        ks, cams = ob.get("view_steps") or [], ob.get("view_cameras") or []
        if not ks or not cams:
            return None
        pl = self.eye.frame(int(ks[-1]), ob["image_png_b64"], cams[-1], key, k_from, int(st.get("step", 0)))
        if pl is not None:
            self.take_plan(pl)
        return pl

    def take_plan(self, pl):
        if pl.get("key") is None:
            return
        self.plan = pl
        self.stats["plans"] += 1

    # -------------------------------------------------------------- decisions
    def decide(self, st):
        t0 = time.perf_counter()
        try:
            return self._decide(st)
        finally:
            self.stats["decide_s"].append(time.perf_counter() - t0)

    def _decide(self, st):
        k = int(st.get("step", 0))
        robot = st.get("robot") or {}
        jl = robot.get("joint_layer") or {}
        if jl.get("down"):
            if self.mode != "down":
                self.stats["falls_seen"] += 1
            self.mode = "down"
            return None
        if jl.get("placed") is not None and jl.get("placed") != self.placed:      # a new rally: stand stiff
            self.placed = jl.get("placed")
            self.mode, self.plan, self.swing, self.serving, self.key = "stand", None, None, None, None
            return BP.stand_plan(robot.get("joints") or [])
        serve = st.get("serve") or {}
        bs = st.get("ball_state")
        if self.mode == "stand":
            if st.get("you_serve") and bs in ("not yet served", "tossed"):
                return self.serve(st, k, serve)
            if bs in ("coming to you", "going to the opponent"):                 # delivered: walk from now on
                self.mode = "walk"
                self.walker.reset()
                self.k_walk = -10
            else:
                return None
        if self.mode != "walk":
            return None
        sk = self.shot_key(st)
        key = sk[0] if sk else None
        if key != self.key:                       # a new shot (or none): the stroke for the last is done
            self.key = key
            if key is not None and (self.plan or {}).get("key") != key:
                self.plan = None
            if key is not None:
                self.swing = None
        if k - self.k_walk < 2:
            return None
        self.k_walk = k
        me = np.array([float(robot.get("x", 0.0)), float(robot.get("y", -1.6))])
        pl = self.plan if (key is not None and self.plan and self.plan.get("key") == key) else None
        tgt = np.asarray(self.HOME, float)
        t_rem = 1.0
        if pl is not None and pl.get("k_c") is not None and pl.get("in", True):
            tgt = np.asarray(pl["target"], float)
            t_rem = max(0.05, (pl["k_c"] - k) * DT)
        elif pl is not None and not pl.get("in", True):
            self.stats["let_go"] += 1 if self.swing is None and not pl.get("_counted") else 0
            pl["_counted"] = True
        self.target = tgt
        cmd = self.command(robot, me, tgt, t_rem)
        row15 = self.walker.step(robot, cmd)
        self.stats["walk_steps"] += 1
        arms = self.stroke_rows(k, pl)
        if arms is None:
            return WK.Walker.plan(row15)
        r15 = [round(float(x), 5) for x in row15]
        return {"type": "plan", "groups": ["legs", "waist", "arms"], "q": [r15 + list(a) for a in arms]}

    def command(self, robot, me, tgt, t_rem):
        e = tgt - me
        d = float(np.hypot(*e))
        jl = robot.get("joint_layer") or {}
        q = (jl.get("imu") or {}).get("quat") or [1, 0, 0, 0]
        yaw = WK.yaw_of(q)
        wz = float(np.clip(2.0 * math.atan2(math.sin(math.pi / 2 - yaw), math.cos(math.pi / 2 - yaw)),
                           -self.W_MAX, self.W_MAX))
        if d < self.DEAD:
            return (0.0, 0.0, wz if abs(wz) > 0.1 else 0.0)
        sp = min(max(self.K_POS, 1.0 / max(t_rem - 0.15, 0.2)) * d, math.sqrt(2 * self.A_MAX * d))
        v = e / d * sp
        c, s = math.cos(yaw), math.sin(yaw)
        f, l = c * v[0] + s * v[1], -s * v[0] + c * v[1]
        f = float(np.clip(f, -self.V_BACK, self.V_FWD))
        l = float(np.clip(l, -self.V_SIDE, self.V_SIDE))
        if math.hypot(f, l) < 0.12:              # below the policy's walking threshold: a small step's worth
            n = math.hypot(f, l) or 1.0
            f, l = 0.12 * f / n, 0.12 * l / n
        return (f, l, wz)

    def stroke_rows(self, k, pl):
        """The canned forehand's arm rows to send now (or None)."""
        if pl is None or pl.get("k_c") is None or not pl.get("in", True):
            return None
        k_c = int(pl["k_c"])
        if self.swing is None:
            if k_c - k > ROW + 1 + self.SEND:
                return None
            rows = BP.canned_rows(k, k_c)
            if rows is None:
                return None
            self.swing = {"k_sent": k, "k_c": k_c}
            self.stats["strokes"] += 1
            return rows
        sw = self.swing
        start = sw["k_c"] - ROW                     # the step its first moving row takes effect
        if k < start + self.RETIME_STEPS and abs(k_c - sw["k_c"]) >= self.RETIME_DK:
            rows = BP.canned_rows(k, k_c)
            if rows is not None:
                sw.update(k_sent=k, k_c=k_c)
                self.stats["retimes"] += 1
                return rows
        return None

    # -------------------------------------------------------------- the serve (stiff stand)
    def serve(self, st, k, serve):
        robot = st.get("robot") or {}
        me = np.array([float(robot.get("x", 0.0)), float(robot.get("y", -1.6))])
        point = st.get("point")
        t_now = k * DT
        sv = self.serving
        if sv is None or sv.get("point") != point:
            if serve.get("phase") != "open" and float(serve.get("opens_in_s") or 0) > 0.3:
                return None
            row = BP.SERVE_ROW["right" if serve.get("court") == "right" else "left"]
            rel = BP.HIT_TABLE[row]
            pc = np.array([me[0] + rel[0], me[1] + rel[1], rel[2]])
            z0, h = min(1.8, pc[2] + 0.7), 0.5
            self.serving = sv = {"point": point, "toss": [round(float(pc[0]), 4), round(float(pc[1]), 4), round(z0, 4)],
                                 "height": h, "toss_steps": BP.toss_steps(z0, h, pc[2]), "row": row, "tossed": False,
                                 "swung": False, "toss_at": t_now + max(0.0, float(serve.get("opens_in_s") or 0)) + 0.05}
        if not sv["tossed"]:
            if t_now >= sv["toss_at"]:
                sv["tossed"] = True
                self.stats["serves"] += 1
                return {"type": "toss", "pos": sv["toss"], "height": sv["height"]}
            return None
        if not sv["swung"] and serve.get("tossed_at_step") is not None:
            sv["swung"] = True
            rows = BP.canned_rows(k, int(serve["tossed_at_step"]) + sv["toss_steps"], sv["row"])
            if rows is not None:
                return {"type": "plan", "groups": ["arms"], "q": rows}
        return None

    def summary(self):
        return {"decide_s": _pct(self.stats["decide_s"]), "perceive_s": _pct(self.eye.stats["perceive_s"]),
                "fit_s": _pct(self.eye.stats["fit_s"]),
                **{k: v for k, v in self.stats.items() if k not in ("decide_s",)}}

    # -------------------------------------------------------------- x1 over HTTP
    def play(self, c):
        import multiprocessing as mp
        try:
            period = float(((c.call("spec") or {}).get("timing") or {}).get("period_s") or DT)
        except Exception:  # noqa: BLE001
            period = DT
        ctx = mp.get_context("fork")
        q_in, q_out = ctx.Queue(), ctx.Queue()
        eye = ctx.Process(target=_eye_proc, args=(self.f, self.spec.get("court") or {}, q_in, q_out), daemon=True,
                          name="engref-eye")
        eye.start()
        futs = []
        last_k = None
        try:
            while True:
                t_obs = time.monotonic()
                v = c.call("observe", {})
                now = v.get("now") or v.get("state") or {}
                if now.get("done"):
                    self._dump()
                    return now
                if v.get("http_status") or now.get("world") is None:
                    time.sleep(0.05)
                    continue
                if now.get("world") == "frozen":
                    if now.get("phase") == "review" and not (now.get("ready") or {}).get(c.seat):
                        why, plan = self.review(now)
                        c.call("ready", {"why": why, "plan": plan})
                    time.sleep(0.05)
                    continue
                k = int(now.get("step", 0))
                if k == last_k:
                    time.sleep(0.3 * period)
                    continue
                last_k = k
                ob = v.get("observation") or {}
                sk = self.shot_key(now)
                if sk is not None and ob.get("image_png_b64"):
                    ks, cams = ob.get("view_steps") or [], ob.get("view_cameras") or []
                    if ks and cams:
                        q_in.put((int(ks[-1]), ob["image_png_b64"], cams[-1], sk[0], sk[1], k))
                while True:
                    try:
                        pl = q_out.get_nowait()
                    except Exception:  # noqa: BLE001  (empty)
                        break
                    if pl == "stats":
                        continue
                    self.take_plan(pl)
                body = self.decide(now)
                if body is not None:
                    futs.append(c.act(body, wait=False))
                keep = []
                for f in futs:
                    if f.done():
                        try:
                            r = f.result()
                        except Exception:  # noqa: BLE001
                            self.stats["refused"] += 1
                            continue
                        te = r.get("took_effect") if isinstance(r, dict) else None
                        if (r.get("http_status") and int(r["http_status"]) >= 400) or \
                                (isinstance(te, dict) and te.get("rejected")):
                            self.stats["refused"] += 1
                    else:
                        keep.append(f)
                futs = keep
                time.sleep(max(0.0, 1.85 * period - (time.monotonic() - t_obs)))
        finally:
            try:
                q_in.put(None)
                eye.join(timeout=2)
                if eye.is_alive():
                    eye.terminate()
            except Exception:  # noqa: BLE001
                pass

    def _dump(self):
        out = os.environ.get("ENGREF_STATS")
        if out:
            import json
            with open(out, "w") as fh:
                json.dump(self.summary(), fh, indent=1, default=str)


def _eye_proc(f_px, court, q_in, q_out):
    """The perception process: frames in, plans out (the newest frame first: older queued frames are skipped)."""
    eye = Eye(f_px, BP.Court(court))
    while True:
        item = q_in.get()
        if item is None:
            return
        try:
            while True:                            # skip to the newest frame
                nxt = q_in.get_nowait()
                if nxt is None:
                    return
                item = nxt
        except Exception:  # noqa: BLE001  (empty)
            pass
        try:
            pl = eye.frame(*item)
        except Exception as exc:  # noqa: BLE001
            print(f"[engref eye] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            pl = None
        if pl is not None:
            q_out.put(pl)
