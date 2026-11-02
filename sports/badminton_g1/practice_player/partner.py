"""G1 badminton's practice player, a black box (decided 10-21; sport.toml [devworld.practice_player]).

A player program of its own, written for practice only: it is not the official opponent (opponent.py, the reference
G1 of format match) and not the reference player (builtin_players.py, engref.py); it shares no code with them. It
runs in its own container next to a seat's practice service (core/practice_player.py serves it) and plays robot B of
a practice world (opponent "practice_player") through the player's interface only: that robot's observation (the
whitelisted state and the head cameras' PNG) and /spec, acts at the skill layer (act / move / toss). No ground truth,
no simulator import (numpy and pillow).

v2 (G1FIX 11-02): it receives serves and returns, and its serves are legal (README.md, the practice player):

  sight   the orange cork in each head camera's tile (red over blue, green between), its pixel centroid -> a ray
          (/spec cameras: the pinhole's focal length; view_cameras: each frame's pose)
  toss    the other's toss before its serve (state serve.tossed_at_step): the cork falls straight down from the
          toss point (a toss has no horizontal speed), and its rays over the fall fix that point; the serve starts
          where the toss is at the heard serve
  track   the rays of the shot under way, fit by the flight with drag (/spec shuttle: g, K) from its start at the
          heard time: a serve's start from the toss (a few cm) or, without one, from the service law (the server
          stands at its spot and hits below 1.15 m: about 0.4 m); another shot's start on the hitter's half (loose);
          from the toss's start only the speed is fit (from the second frame on, up to the 11th), else the start and
          the speed (a gravity-only linear start, then Gauss-Newton on the rays' misses; from the third frame on)
  play    a cooperative partner: on each new fit, the contact on the predicted flight that needs the least walking
          among the heights its arm reaches (0.5-1.7 m), at least the act's lead + 0.2 s ahead; a high shot to the
          middle of your half (launch 50 degrees, else 60 or 40), the racket state from the impact law
          (/spec racket_contact, no slip), the stance left to the platform; again as the fit moves (an act replaces
          the stroke under way), never in the last 0.3 s; after its hit it walks back to the middle of its court
  serve   a rotation of two legal serves per service court, a normal one (high, towards the middle of the service
          court) and the hardest one it delivers legally (the receiver at its spot needs the most time to reach it),
          from serves a G1 delivered legally from its spot (SERVES: measured, README.md); the toss timed on its own
          call grid (it is called every `every` control steps when it has no act in flight), so the shuttle meets
          the stroke to the step

    Partner(spec, seat, seed=0).act(view) -> an act body or None     (core/local.py's player interface)
"""
from __future__ import annotations

import base64
import io
import math
import os

import numpy as np

TILE = (480, 360)
DT = 0.01
# Legal serves: the act relative to the pelvis at its spot and the toss `drop` m above the contact (released from
# rest), each delivered legally by this player in its practice world (G1FIX 11-02: 34 candidate serves of the
# feasibility gate's, 10-20 serves each, then the chosen ones again; README.md, the practice player). Per court scale
# and service court: the normal serve (high, towards the middle of the service court) first, then the hard one (the
# legal one a receiver at its spot needs the most time to reach: short and flat, to either court).
SERVES = {"0.4": {
    "right": [{"kind": "normal", "pos": [0.65, 0.25, 1.1], "normal": [-0.18711, 0.33901, 0.92199],
               "vel": [-1.2611, 2.2848, 3.6909], "drop": 0.35},
              {"kind": "hard", "pos": [0.65, 0.25, 1.1], "normal": [-0.27521, 0.4782, 0.83402],
               "vel": [-1.6514, 2.8693, 2.4813], "drop": 0.35}],
    "left": [{"kind": "normal", "pos": [0.75, 0.0, 1.1], "normal": [0.0627, 0.39643, 0.91592],
              "vel": [0.481, 3.0417, 4.5046], "drop": 0.35},
             {"kind": "hard", "pos": [0.75, 0.0, 1.1], "normal": [0.05483, 0.54157, 0.83886],
              "vel": [0.3153, 3.1145, 2.3012], "drop": 0.35}]}}
TOSS_LEAD = 64                    # control steps from the serve act's effect to the toss's effect (a multiple of EVERY)


def _cork(img):
    r, g, b = (img[..., i].astype(np.int16) for i in range(3))
    m = (r > 90) & (r - b > 45) & (g > b) & (g - b < 0.75 * (r - b))
    ys, xs = np.nonzero(m)
    if len(xs) < 3 or len(xs) > 4000:
        return None
    if xs.min() <= 0 or ys.min() <= 0 or xs.max() >= img.shape[1] - 1 or ys.max() >= img.shape[0] - 1:
        return None
    return float(xs.mean()) + 0.5, float(ys.mean()) + 0.5


class Partner:
    every_s = 0.04
    EVERY = 4                     # control steps between its calls (sport.toml [devworld.practice_player] every)
    MIN_FRAMES = 3                # frames before a fit
    MAX_ACTS, RELOOK, LAST_S = 8, 0.08, 0.3
    WALK = 0.4                    # m/s: how fast it counts on walking to a contact (FALCON under the platform's stance)
    # the stroke's variants, tried in turn while the platform cannot do the last one (its observation's `command`
    # says whether the act's stroke is in force): where the racket head meets the shuttle from the pelvis (m right,
    # m ahead; None: the platform's stance), the return's launch angle (deg) and the contact heights (m). The
    # platform's arm takes a lifting face best low and in front of the pelvis (0.6-0.9 m high, 0.7 m ahead: the acts
    # it executed in the drills, README.md), so the stance is set behind the contact: a serve that falls at the
    # receiver is met lower and later, after a step back
    VARIANTS = ((0.1, 0.7, 65.0, 0.6, 0.85, 0.6), (0.3, 0.7, 65.0, 0.6, 0.85, 0.6), (-0.2, 0.7, 65.0, 0.6, 0.85, 0.6),
                (0.1, 0.95, 60.0, 0.6, 0.9, 0.6), (0.55, 0.0, 50.0, 0.8, 1.15, 0.9), (None, None, 50.0, 0.6, 1.6, 1.05))
    if os.environ.get("PARTNER_LADDER") == "0":         # diagnostics: the platform's stance only
        VARIANTS = ((None, None, 50.0, 0.6, 1.6, 1.05),)

    def __init__(self, spec, seat, seed=0):
        self.spec = spec
        cams = spec.get("cameras") or [{}]
        self.f = float(cams[0].get("focal_px", 0.5 * TILE[1] / math.tan(math.radians(29.0))))
        c = spec.get("court") or {}
        self.scale = float(c.get("scale_of_bwf", 0.4))
        self.X, self.Y = float(c.get("singles_half_width_m", 2.59 * self.scale)), float(c.get("half_length_m", 6.7 * self.scale))
        self.net = float(c.get("net_top_m", 1.524))
        self.spots = {True: c.get("serve_spot_right_court_xy") or [0.268, -1.6],
                      False: c.get("serve_spot_left_court_xy") or [-0.768, -1.6]}
        sh = spec.get("shuttle") or {}
        self.g = 9.81
        self.k = float(sh.get("K_per_m", self.g / 6.8 ** 2))
        act = spec.get("act") if isinstance(spec.get("act"), dict) else {}
        lead = (spec.get("action") or {}).get("layer_delay_steps")
        if lead is None:
            lead = act.get("lead_steps", round(float(act.get("lead_game_s", 0.11)) / DT))
        self.lead_steps = int(lead)
        self.lead = self.lead_steps * DT
        self.n_serves = 0
        self.shot, self.toss, self.serving, self.back = None, None, None, None
        self.log = [] if os.environ.get("PARTNER_DEBUG") == "1" else None   # diagnostics (diag/ppdrill)

    # ------------------------------------------------------------------ the flight
    def _integrate(self, X, ts, dt=0.002):
        """Flights X (B, 6) = (p, v) at time 0 -> positions (B, len(ts), 3) at the sorted times ts (s >= 0)."""
        p, v = X[:, :3].copy(), X[:, 3:].copy()
        out = np.empty((len(X), len(ts), 3))
        t, i = 0.0, 0
        gv = np.array([0.0, 0.0, -self.g])
        while i < len(ts):
            while i < len(ts) and ts[i] <= t + 1e-9:
                out[:, i] = p
                i += 1
            v = v + (gv - self.k * np.sqrt((v * v).sum(1, keepdims=True)) * v) * dt
            p = p + v * dt
            t += dt
        return out

    def _path(self, p, v, t_max=2.5, dt=0.01):
        """[(t, p, v)] every dt until the floor."""
        out, p, v, t = [], np.array(p, float), np.array(v, float), 0.0
        gv = np.array([0.0, 0.0, self.g])
        while t < t_max and p[2] > 0.0:
            for _ in range(5):
                v = v - (self.k * math.sqrt(float(v @ v)) * v + gv) * (dt / 5)
                p = p + v * (dt / 5)
            t += dt
            out.append((t, p.copy(), v.copy()))
        return out

    def _fall(self, drop):
        """Control steps a shuttle released from rest takes to fall `drop` m (1 ms steps)."""
        z, v, n = 0.0, 0.0, 0
        while z < drop and n < 5000:
            v += (self.g - self.k * v * v) * 0.001
            z += v * 0.001
            n += 1
        return int(round(n * 0.001 / DT))

    # ------------------------------------------------------------------ sight
    def _rays(self, view, k_from, seen):
        """The cork's rays (t, origin, direction) in the frames of this view from step k_from on (each frame once)."""
        obs = view.get("observation") or {}
        cams, steps = obs.get("view_cameras"), obs.get("view_steps")
        if not cams or not steps or not obs.get("image_png_b64"):
            return []
        from PIL import Image
        img = np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB"))
        one_row = img.shape[0] // TILE[1] == 1          # the every-step camera: one frame, its cameras side by side
        out = []
        for col, k in enumerate(steps):
            if k in seen or k < k_from:
                continue
            seen.add(k)
            for row in range(len(cams[col])):
                r, c = (0, row) if one_row else (row, col)
                uv = _cork(img[r * TILE[1]:(r + 1) * TILE[1], c * TILE[0]:(c + 1) * TILE[0]])
                if uv is None:
                    continue
                cam = cams[col][row]
                pos, fwd, up = (np.asarray(cam[x], float) for x in ("pos", "forward", "up"))
                d = fwd + np.cross(fwd, up) * (uv[0] - TILE[0] / 2) / self.f - up * (uv[1] - TILE[1] / 2) / self.f
                out.append((k * DT, pos, d / np.linalg.norm(d)))
        return out

    # ------------------------------------------------------------------ the other's toss
    def _toss_fit(self):
        """The toss point and vertical speed at the toss step from its rays: (px, py, pz, vz) or None."""
        T = self.toss
        rays = T["rays"]
        if len({t for t, _, _ in rays}) < 4:
            return None
        ts = np.array([t - T["t0"] for t, _, _ in rays])
        O = np.array([o for _, o, _ in rays])
        P = np.array([np.eye(3) - np.outer(d, d) for _, _, d in rays])
        ez = np.array([0.0, 0.0, 1.0])
        A = np.concatenate([P, (P @ ez * ts[:, None])[:, :, None]], 2).reshape(-1, 4)
        B = np.einsum("nij,nj->ni", P, O + 0.5 * self.g * (ts ** 2)[:, None] * ez).reshape(-1)
        x = np.linalg.lstsq(A, B, rcond=None)[0]
        order = np.argsort(ts)

        def res(x):
            X = np.array([[x[0], x[1], x[2], 0.0, 0.0, x[3]]])
            Q = np.empty((len(ts), 3))
            Q[order] = self._integrate(X, ts[order])[0]
            return np.einsum("nij,nj->ni", P, Q - O).reshape(-1)
        for _ in range(3):
            r0 = res(x)
            J = np.stack([(res(x + e) - r0) / 1e-4 for e in np.eye(4) * 1e-4], 1)
            x = x + np.linalg.lstsq(J, -r0, rcond=None)[0]
        rms = float(np.sqrt(np.mean(res(x) ** 2) * 3))
        return x if np.isfinite(rms) and rms < 0.02 else None

    def _toss_at(self, t):
        T = self.toss
        if T is None or T.get("fit") is None or t < T["t0"]:
            return None
        x = T["fit"]
        return self._integrate(np.array([[x[0], x[1], x[2], 0.0, 0.0, x[3]]]), np.array([t - T["t0"]]))[0, 0]

    # ------------------------------------------------------------------ the shot's flight
    def _prior(self, st, t_hit):
        """The shot's start at the heard time: (mean (3), spread (3), its source)."""
        tsp = float(st.get("t_since_played") or 0.0)
        serve = any(h.get("what") == "serve" and h.get("who") == "opponent" and
                    abs(float(h.get("t_ago_s", -9)) - tsp) < 0.015 for h in st.get("heard") or [])
        if serve:
            q = self._toss_at(t_hit) if self.toss is not None and self.toss["point"] == st.get("point") else None
            if q is not None and 0.3 <= q[2] <= 1.3:
                return q, np.array([0.05, 0.08, 0.05]), "toss"
            right = (st.get("serve") or {}).get("court") == "right"
            sx, sy = self.spots[right]                    # its spot in the server's frame, mirrored into ours
            return np.array([-sx - 0.4, -sy - 0.35, 0.9]), np.array([0.4, 0.35, 0.2]), "spot"
        return np.array([0.0, 1.6, 1.4]), np.array([1.5, 0.8, 0.5]), "shot"

    def _fit_from(self, mu):
        """A serve's flight from a known start (the toss at the heard serve): its speed there through the rays,
        (t_hit, mu, v) or None. Three unknowns: well posed from the second frame on."""
        S = self.shot
        rays = S["rays"]
        ts = np.array([t - S["t_hit"] for t, _, _ in rays])
        O = np.array([o for _, o, _ in rays])
        P = np.array([np.eye(3) - np.outer(d, d) for _, _, d in rays])
        gz = np.array([0.0, 0.0, -self.g])
        A = (P * ts[:, None, None]).reshape(-1, 3)              # no drag: P (mu + v t + g t^2 / 2 - o) = 0
        B = np.einsum("nij,nj->ni", P, O - mu[None] - 0.5 * gz * (ts ** 2)[:, None]).reshape(-1)
        v = np.linalg.lstsq(A, B, rcond=None)[0]
        order = np.argsort(ts)

        def res(V):
            X = np.hstack([np.repeat(mu[None], len(V), 0), V])
            Q = np.empty((len(V), len(ts), 3))
            Q[:, order] = self._integrate(X, ts[order])
            return np.einsum("nij,bnj->bni", P, Q - O[None]).reshape(len(V), -1)
        for _ in range(5):
            R = res(np.vstack([v, v + np.eye(3) * 1e-4]))
            J = ((R[1:] - R[:1]) / 1e-4).T
            dv = np.linalg.lstsq(J, -R[0], rcond=None)[0]
            v = v + dv
            if np.abs(dv).max() < 1e-3:
                break
        rms = float(np.sqrt(np.mean(res(v[None])[0] ** 2) * 3))
        if not np.isfinite(rms) or rms > 0.03 or not 3.0 <= float(np.linalg.norm(v)) <= 20.0:
            return None
        return S["t_hit"], mu.copy(), v

    def _fit(self):
        """(t0, p0, v0) at the first ray's time through the shot's rays and its start prior, or None."""
        S = self.shot
        rays = S["rays"]
        n_fr = len({t for t, _, _ in rays})
        if S["prior"][2] == "toss" and 2 <= n_fr < 12:
            return self._fit_from(np.asarray(S["prior"][0], float))
        if n_fr < self.MIN_FRAMES:
            return None
        t0 = rays[0][0]
        ts = np.array([t - t0 for t, _, _ in rays])
        O = np.array([o for _, o, _ in rays])
        P = np.array([np.eye(3) - np.outer(d, d) for _, _, d in rays])
        mu, sig, _ = S["prior"]
        dh = t0 - S["t_hit"]
        w = 0.005 / sig                                   # a ray's miss of 5 mm against the prior's spread
        gz = np.array([0.0, 0.0, -self.g])
        A = np.concatenate([P, P * ts[:, None, None]], 2).reshape(-1, 6)
        B = np.einsum("nij,nj->ni", P, O - 0.5 * gz * (ts ** 2)[:, None]).reshape(-1)
        Ap = np.zeros((3, 6))
        for i in range(3):
            Ap[i, i], Ap[i, 3 + i] = w[i], -w[i] * dh
        Bp = w * (mu - 0.5 * gz * dh * dh)
        x = np.linalg.lstsq(np.vstack([A, Ap]), np.r_[B, Bp], rcond=None)[0]
        order = np.argsort(ts)

        def res(X):                                       # (B, 6) -> (B, n)
            Q = np.empty((len(X), len(ts), 3))
            Q[:, order] = self._integrate(X, ts[order])
            r = np.einsum("nij,bnj->bni", P, Q - O[None]).reshape(len(X), -1)
            v = X[:, 3:]
            acc = -self.k * np.sqrt((v * v).sum(1, keepdims=True)) * v + gz
            start = X[:, :3] - v * dh + 0.5 * acc * dh * dh   # back to the heard time
            return np.hstack([r, w * (start - mu)])
        eps = 1e-4
        for _ in range(5):
            R = res(np.vstack([x, x + np.eye(6) * eps]))
            J = ((R[1:] - R[:1]) / eps).T
            dx = np.linalg.lstsq(J, -R[0], rcond=None)[0]
            x = x + dx
            if np.abs(dx).max() < 1e-4:
                break
        rr = res(x[None])[0]
        rms = float(np.sqrt(np.mean(rr[:-3] ** 2) * 3))
        if not np.isfinite(rms) or rms > 0.03:
            return None
        return t0, x[:3], x[3:]

    # ------------------------------------------------------------------ the play
    def act(self, view):
        st = view["state"]
        k = int(st.get("step", 0))
        now = k * DT
        rb = st.get("robot") or {}
        me = np.array([rb.get("x", 0.0), rb.get("y", -1.6)])
        serve = st.get("serve") or {}
        point = st.get("point")
        bs = st.get("ball_state")
        if st.get("you_serve") and serve.get("phase") in ("waiting", "open"):
            return self._serve(serve, point, me, k)
        if self.serving and self.serving["point"] == point and not self.serving["tossed"]:
            return self._toss_now(k)
        if bs == "tossed" and not st.get("you_serve") and serve.get("tossed_at_step") is not None:
            kt = int(serve["tossed_at_step"])                # the other's toss: its rays to the toss fit
            if self.toss is None or self.toss["key"] != (point, kt):
                self.toss = {"key": (point, kt), "point": point, "t0": kt * DT, "rays": [], "seen": set(), "fit": None}
            got = self._rays(view, kt + 2, self.toss["seen"])
            if got:
                self.toss["rays"] += got
                self.toss["fit"] = self._toss_fit()
            return None
        if bs == "coming to you":
            since = float(st.get("t_since_played") or 0.0)
            k_hit = k - int(round(since / DT))
            key = (point, k_hit)
            if self.shot is None or self.shot["key"] != key:
                self.shot = {"key": key, "t_hit": k_hit * DT, "rays": [], "seen": set(), "acts": [], "plan": None,
                             "prior": self._prior(st, k_hit * DT), "vi": 0, "check": False, "ok": False,
                             "order": None}
            S = self.shot
            S["rays"] += self._rays(view, k_hit + 2, S["seen"])
            retry = False
            if S["check"] and now >= S["acts"][-1] + self.lead + 0.005:     # did the platform take the last act?
                cmd = st.get("command")
                S["check"] = False
                walking = float(np.linalg.norm((rb.get("walk") or [0.0, 0.0, 0.0])[:2])) > 0.05
                if isinstance(cmd, dict) and isinstance(cmd.get("contact_in_s"), (int, float)):
                    S["ok"] = True
                elif walking and S["order"] is not None and self.VARIANTS[S["order"][S["vi"]]][0] is None:
                    pass                                # the platform's move-first: it walks towards the contact
                                                        # (no swing yet); the same act again as it closes in
                elif len(self.VARIANTS) > 1:            # not executed, or a walk with no swing: the next variant
                    S["vi"] += 1
                    S["plan"], retry = None, S["vi"] < len(self.VARIANTS)
            if len(S["acts"]) >= self.MAX_ACTS or (S["acts"] and now < S["acts"][-1] + self.RELOOK and not retry):
                return None
            if S["plan"] is not None and S["plan"]["t_c"] - now < self.LAST_S + self.lead:
                return None                                 # the stroke under way stays
            got = self._fit()
            if got is None:
                return None
            return self._return(got, now, me)
        if self.shot is not None and self.shot["acts"] and self.back != self.shot["key"] and bs == "going to the opponent":
            self.back = self.shot["key"]
            return {"type": "move", "base": [0.0, round(-0.45 * self.Y, 3)]}
        return None

    def _return(self, fit, now, me):
        t0, p0, v0 = fit
        S = self.shot
        t_min = now + self.lead + 0.2
        path = [(t0 + t, q, qv) for t, q, qv in self._path(p0, v0, t_max=2.6)]
        if S["vi"] >= len(self.VARIANTS):
            return None
        if S.get("order") is None:                     # a shot that comes down in front of it or leaves a second
            S["order"] = list(range(len(self.VARIANTS)))   # or more (a high, deep or central one): the platform's
            if len(self.VARIANTS) > 1:                 # stance first; one that falls at or behind it soon: the
                down = [(tc, q) for tc, q, qv in path   # front-low variants first
                        if tc >= t_min and q[1] <= -0.35 and 0.9 <= q[2] <= 1.2 and qv[2] < 0]
                ahead = max([q[1] - me[1] for _, q in down] or [-9.0])
                late = max([tc for tc, _ in down] or [0.0]) - now
                if ahead > 0.15 or late >= 0.95:
                    S["order"] = [len(self.VARIANTS) - 1] + list(range(len(self.VARIANTS) - 1))
        r_, f_, th_, zlo, zhi, zc = self.VARIANTS[S["order"][S["vi"]]]
        best = None
        hx, hy = (0.35, 0.3) if r_ is None else (r_, f_)
        for tc, q, qv in path:
            if tc < t_min or q[1] > -0.35 or not zlo <= q[2] <= zhi:
                continue
            walk = float(np.hypot(q[0] - hx - me[0], q[1] - hy - me[1]))
            room = self.WALK * max(0.0, tc - now - self.lead - 0.4)    # m it can walk by then
            cost = 4.0 * max(0.0, walk - 0.25 - room) + 0.5 * walk + abs(q[2] - zc)
            if best is None or cost < best[0]:
                best = (cost, tc, q, qv)
        if best is None:                                    # no contact for this variant: the next one
            S["vi"] += 1 if len(self.VARIANTS) > 1 else 0
            return None
        _, tc, q, qv = best
        pl = S["plan"]
        if pl is not None and abs(pl["t_c"] - tc) < 0.04 and float(np.linalg.norm(pl["q"] - q)) < 0.08:
            return None                                     # the stroke under way is still right
        vi = S["vi"]
        base = None if r_ is None else [float(np.clip(q[0] - r_, -1.5, 1.5)), float(np.clip(q[1] - f_, -3.4, -0.4))]
        body = self._stroke(q, qv, tc - now - self.lead, th_, base)
        if body is None and len(self.VARIANTS) > 1:        # no return this variant can play: the next one
            S["vi"] += 1
        return self._sent(S, body, now, tc, q, me, fit, vi)

    def _sent(self, S, body, now, tc, q, me, fit, how):
        t0, p0, v0 = fit
        if self.log is not None and len(self.log) < 2000:
            self.log.append({"key": list(S["key"]), "now": round(now, 3), "src": S["prior"][2], "n_rays": len(S["rays"]),
                             "p0": np.round(p0, 3).tolist(), "v0": np.round(v0, 3).tolist(), "t0": round(t0, 3),
                             "t_c": round(tc, 3), "q": np.round(q, 3).tolist(), "me": np.round(me, 3).tolist(),
                             "vi": how, "act": None if body is None else {k: body[k] for k in ("t", "vel", "normal")}})
        if body is None:
            return None
        S["acts"].append(now)
        S["plan"] = {"t_c": tc, "q": q}
        S["check"] = True
        return body

    def _stroke(self, q, qv, t, th0=50.0, base=None):
        """The act for a high shot from q (the shuttle arriving at qv) to the middle of the other half (launch th0
        degrees, else 10 degrees steeper or flatter), its pelvis at `base` (None: the platform's stance), or None."""
        aim = np.array([0.0, 0.65 * self.Y])
        d = aim - q[:2]
        H = float(np.linalg.norm(d))
        hd = d / H
        for th_deg in (th0, th0 + 10.0, th0 - 10.0):
            th = math.radians(th_deg)
            for sp in np.linspace(3.0, 12.0, 37):
                v = np.array([hd[0] * sp * math.cos(th), hd[1] * sp * math.cos(th), sp * math.sin(th)])
                path = self._path(q, v, t_max=3.0)
                land = path[-1][1]
                if float(np.hypot(*(land[:2] - q[:2]))) < H:
                    continue
                over = next((p[2] for _, p, _ in path if p[1] >= 0.0), -1.0)
                if over < self.net + 0.2:
                    break
                dv = v - qv
                n = dv / np.linalg.norm(dv)
                kk = (1.0 + 0.52) / (1.0 + 0.0051 / 0.25)
                vn = float(qv @ n)
                vel = qv - vn * n + (vn + float(np.linalg.norm(dv)) / kk) * n
                if float(np.linalg.norm(vel)) > 8.0:
                    break
                body = {"type": "act", "t": round(float(t), 3), "pos": np.round(q, 4).tolist(),
                        "normal": np.round(n, 5).tolist(), "vel": np.round(vel, 4).tolist()}
                if base is not None:
                    body["base"] = [round(base[0], 4), round(base[1], 4)]
                return body
        return None

    # ------------------------------------------------------------------ the serve
    def _serve(self, serve, point, me, k):
        if self.serving and self.serving["point"] == point:
            return self._toss_now(k)
        if serve.get("phase") != "open" or float(serve.get("deadline_in_s") or 3.0) > 2.6:
            return None                                 # the robot settled: 0.4 s after the serve opens
        table = SERVES.get(min(SERVES, key=lambda s: abs(float(s) - self.scale)))
        opts = table["right" if serve.get("court") == "right" else "left"]
        r = opts[self.n_serves % len(opts)]             # normal, hard, normal, ...
        self.n_serves += 1
        pc = np.array([me[0] + r["pos"][0], me[1] + r["pos"][1], r["pos"][2]])
        n_fall = self._fall(r["drop"])
        self.serving = {"point": point, "tossed": False, "kind": r["kind"],
                        "toss": (pc + np.array([0.0, 0.0, r["drop"]])).round(4).tolist(),
                        "k_toss": k + TOSS_LEAD}          # takes effect TOSS_LEAD after the act's effect
        return {"type": "act", "t": round((TOSS_LEAD + n_fall) * DT, 3), "pos": pc.round(4).tolist(),
                "normal": r["normal"], "vel": r["vel"], "base": [round(float(me[0]), 4), round(float(me[1]), 4)]}

    def _toss_now(self, k):
        sv = self.serving
        if not sv["tossed"] and k >= sv["k_toss"]:
            sv["tossed"] = True
            return {"type": "toss", "pos": sv["toss"], "height": 0.0}
        return None
