"""G1 badminton's practice player, a black box (decided 10-21; sport.toml [devworld.practice_player]).

A player program of its own, written for practice only: it is not the official opponent (opponent.py, the reference
G1 of format match) and not the reference player (builtin_players.py); it shares no code with either. It runs in its
own container next to a seat's practice service (core/practice_player.py serves it) and plays robot B of a practice world (opponent
"practice_player") through the player's interface only: that robot's observation (the whitelisted state and the head cameras' PNG)
and /spec, acts at the skill layer (act / move / toss). No ground truth, no simulator import (numpy and pillow).

  sight   the orange cork in each head camera's tile (red over blue, green between), its pixel centroid -> a ray
          (/spec cameras: the pinhole's focal length; view_cameras: each frame's pose)
  track   the rays since the shot, fit by the flight with drag (/spec shuttle: g, K) from a gravity-only linear start,
          a few Gauss-Newton steps on the rays' misses
  play    a cooperative partner: when the fit holds, the first point on the predicted flight that comes down through
          1.0-1.4 m on its half, a high shot to the middle of your half (launch 50 degrees), the racket state from the
          impact law (/spec racket_contact: e = 0.52, no slip), the stance left to the platform; again 0.12 s later
          with more rays (at most 3 acts a shot); after its hit it walks back to the middle of its court
  serve   a high serve to the middle of the service court: the act and the toss of a serve a G1 delivered legally
          from its spot (SERVES, per court scale), timed from the serve's opening

    Partner(spec, seat, seed=0).act(view) -> an act body or None     (core/local.py's player interface)
"""
from __future__ import annotations

import base64
import io
import math

import numpy as np

TILE = (480, 360)
SERVES = {"0.35": {"right": [{"t": 0.9, "pos": [0.65, 0.25, 1.1], "normal": [-0.1673, 0.3516, 0.9211], "vel": [-1.149, 2.4137, 3.8009], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.65, 0.25, 1.1], "normal": [-0.1984, 0.3304, 0.9227], "vel": [-1.3166, 2.1932, 3.6015], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}], "left": [{"t": 0.9, "pos": [0.75, 0.0, 1.1], "normal": [0.0689, 0.5449, 0.8357], "vel": [0.4075, 3.2216, 2.418], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.75, 0.0, 1.1], "normal": [0.0497, 0.3929, 0.9182], "vel": [0.3624, 2.8652, 4.1729], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}]}, "0.4": {"right": [{"t": 0.9, "pos": [0.65, 0.25, 1.1], "normal": [-0.2723, 0.5993, 0.7528], "vel": [-1.5801, 3.4776, 1.8453], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.75, 0.0, 1.02], "normal": [-0.2937, 0.6163, 0.7307], "vel": [-1.969, 4.1319, 2.3756], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}], "left": [{"t": 0.9, "pos": [0.65, 0.25, 0.95], "normal": [0.0735, 0.3968, 0.915], "vel": [0.5766, 3.1116, 4.6519], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.75, 0.0, 1.1], "normal": [0.0627, 0.3964, 0.9159], "vel": [0.481, 3.0417, 4.5046], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}]}, "0.45": {"right": [{"t": 0.9, "pos": [0.65, 0.25, 1.1], "normal": [-0.1656, 0.3784, 0.9107], "vel": [-1.4373, 3.2835, 5.379], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.75, 0.0, 1.02], "normal": [-0.3311, 0.6614, 0.673], "vel": [-2.2808, 4.5556, 2.1121], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}], "left": [{"t": 0.9, "pos": [0.75, 0.0, 0.95], "normal": [0.0181, 0.4115, 0.9112], "vel": [0.1554, 3.5249, 5.282], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.75, 0.0, 1.02], "normal": [0.0711, 0.4067, 0.9108], "vel": [0.6158, 3.5219, 5.3634], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}]}, "0.5": {"right": [{"t": 0.9, "pos": [0.75, 0.0, 0.95], "normal": [-0.2764, 0.707, 0.6509], "vel": [-2.2015, 5.6315, 2.6617], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.75, 0.0, 1.02], "normal": [-0.3305, 0.6763, 0.6584], "vel": [-2.501, 5.1181, 2.4596], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}], "left": [{"t": 0.9, "pos": [0.75, 0.0, 1.02], "normal": [0.0782, 0.4155, 0.9062], "vel": [0.7619, 4.0476, 6.3045], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.75, 0.0, 1.1], "normal": [0.0483, 0.4262, 0.9033], "vel": [0.5102, 4.499, 7.0131], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}]}}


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
    LOOKS, RELOOK = 3, 0.12

    def __init__(self, spec, seat, seed=0):
        self.spec = spec
        cams = spec.get("cameras") or [{}]
        self.f = float(cams[0].get("focal_px", 0.5 * TILE[1] / math.tan(math.radians(29.0))))
        c = spec.get("court") or {}
        self.scale = float(c.get("scale_of_bwf", 0.4))
        self.X, self.Y = float(c.get("singles_half_width_m", 2.59 * self.scale)), float(c.get("half_length_m", 6.7 * self.scale))
        self.net = float(c.get("net_top_m", 1.524))
        sh = spec.get("shuttle") or {}
        self.g = 9.81
        self.k = float(sh.get("K_per_m", self.g / 6.8 ** 2))
        act = spec.get("act") if isinstance(spec.get("act"), dict) else {}
        self.lead = float(act.get("lead_game_s", 0.22))
        self.rays, self.seen, self.key, self.acts, self.serving, self.back = [], set(), None, [], None, None

    # ------------------------------------------------------------------ the flight
    def _fly(self, p, v, t, dt=0.004):
        p, v = np.array(p, float), np.array(v, float)
        for _ in range(int(round(t / dt))):
            v = v - (self.k * math.sqrt(float(v @ v)) * v + np.array([0.0, 0.0, self.g])) * dt
            p = p + v * dt
        return p, v

    def _fit(self):
        """(t0, p0, v0) through the rays (t, origin, I - d d'), or None."""
        if len({t for t, _, _ in self.rays}) < 5:
            return None
        t0 = self.rays[0][0]
        A, B = [], []
        for t, o, P in self.rays:
            dt = t - t0
            A.append(np.hstack([P, dt * P]))
            B.append(P @ (o + 0.5 * np.array([0.0, 0.0, self.g]) * dt * dt))
        A, B = np.vstack(A), np.concatenate(B)
        x = np.linalg.lstsq(A, B, rcond=None)[0]

        def miss(x):
            out = []
            for t, o, P in self.rays:
                q, _ = self._fly(x[:3], x[3:], t - t0)
                out.append(P @ (q - o))
            return np.concatenate(out)
        for _ in range(4):
            r = miss(x)
            J = np.stack([(miss(x + e) - r) / 1e-4 for e in np.eye(6) * 1e-4], axis=1)
            x = x + np.linalg.lstsq(J, -r, rcond=None)[0]
        rms = float(np.sqrt(np.mean(miss(x) ** 2)))
        return (t0, x[:3], x[3:]) if rms < 0.02 else None

    def _look(self, view, k_from):
        obs = view.get("observation") or {}
        cams, steps = obs.get("view_cameras"), obs.get("view_steps")
        if not cams or not steps or not obs.get("image_png_b64"):
            return
        from PIL import Image
        img = np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB"))
        one_row = img.shape[0] // TILE[1] == 1          # the every-step camera: one frame, its cameras side by side
        for col, k in enumerate(steps):
            if k in self.seen or k < k_from:
                continue
            self.seen.add(k)
            for row in range(len(cams[col])):
                r, c = (0, row) if one_row else (row, col)
                uv = _cork(img[r * TILE[1]:(r + 1) * TILE[1], c * TILE[0]:(c + 1) * TILE[0]])
                if uv is None:
                    continue
                cam = cams[col][row]
                pos, fwd, up = (np.asarray(cam[x], float) for x in ("pos", "forward", "up"))
                d = fwd + np.cross(fwd, up) * (uv[0] - TILE[0] / 2) / self.f - up * (uv[1] - TILE[1] / 2) / self.f
                d = d / np.linalg.norm(d)
                self.rays.append((k * 0.01, pos, np.eye(3) - np.outer(d, d)))

    # ------------------------------------------------------------------ the play
    def act(self, view):
        st = view["state"]
        k = int(st.get("step", 0))
        now = k * 0.01
        rb = st.get("robot") or {}
        me = np.array([rb.get("x", 0.0), rb.get("y", -1.6)])
        serve = st.get("serve") or {}
        point = st.get("point")
        if st.get("you_serve") and serve.get("phase") in ("waiting", "open"):
            return self._serve(serve, point, me, now)
        if self.serving and self.serving["point"] == point and not self.serving["tossed"]:
            if now >= self.serving["toss_at"]:
                self.serving["tossed"] = True
                return {"type": "toss", "pos": self.serving["toss"], "height": 0.0}
            return None
        if st.get("ball_state") == "coming to you":
            since = float(st.get("t_since_played") or 0.0)
            key = (point, round(now - since, 2))
            if key != self.key:
                self.key, self.rays, self.seen, self.acts = key, [], set(), []
            if len(self.acts) >= self.LOOKS or (self.acts and now < self.acts[-1] + self.RELOOK):
                return None
            self._look(view, k - int(round(since / 0.01)) + 2)
            got = self._fit()
            if got is None:
                return None
            return self._return(got, now)
        if self.acts and self.back != self.key and st.get("ball_state") == "going to the opponent":
            self.back = self.key
            return {"type": "move", "base": [0.0, round(-0.45 * self.Y, 3)]}
        return None

    def _return(self, fit, now):
        t0, p0, v0 = fit
        p, v = self._fly(p0, v0, now - t0)
        t, dt = 0.0, 0.01
        while t < 2.5 and p[2] > 0.3:
            p1, v1 = self._fly(p, v, dt)
            t += dt
            if t > self.lead + 0.2 and v1[2] < 0 and 1.0 <= p1[2] <= 1.4 and p1[1] < -0.3:
                return self._stroke(p1, v1, t, now)
            p, v = p1, v1
        return None

    def _stroke(self, q, qv, t, now):
        aim = np.array([0.0, 0.65 * self.Y])
        d = aim - q[:2]
        H = float(np.linalg.norm(d))
        hd = d / H
        th = math.radians(50.0)
        best = None
        for sp in np.linspace(3.0, 14.0, 45):
            p, v = q.copy(), np.array([hd[0] * sp * math.cos(th), hd[1] * sp * math.cos(th), sp * math.sin(th)])
            while p[2] > 0:
                p, v = self._fly(p, v, 0.01, dt=0.002)
            if float(np.hypot(*(p[:2] - q[:2]))) >= H:
                best = sp
                break
        if best is None:
            return None
        vout = np.array([hd[0] * best * math.cos(th), hd[1] * best * math.cos(th), best * math.sin(th)])
        dv = vout - qv
        n = dv / np.linalg.norm(dv)
        kk = (1.0 + 0.52) / (1.0 + 0.0051 / 0.25)
        vn = float(qv @ n)
        vel = qv - vn * n + (vn + float(np.linalg.norm(dv)) / kk) * n
        if float(np.linalg.norm(vel)) > 8.0:
            return None
        self.acts.append(now)
        return {"type": "act", "t": round(float(t - self.lead), 3), "pos": np.round(q, 4).tolist(),
                "normal": np.round(n, 5).tolist(), "vel": np.round(vel, 4).tolist()}

    def _serve(self, serve, point, me, now):
        if self.serving and self.serving["point"] == point:
            if not self.serving["tossed"] and now >= self.serving["toss_at"]:
                self.serving["tossed"] = True
                return {"type": "toss", "pos": self.serving["toss"], "height": 0.0}
            return None
        opens = float(serve.get("opens_in_s") or 0.0)
        if serve.get("phase") != "open" or float(serve.get("deadline_in_s") or 3.0) > 2.6:
            return None                                 # the robot settled: 0.4 s after the serve opens
        table = SERVES.get(min(SERVES, key=lambda s: abs(float(s) - self.scale)))
        r = table["right" if serve.get("court") == "right" else "left"][0]
        pc = np.array([me[0] + r["pos"][0], me[1] + r["pos"][1], r["pos"][2]])
        self.serving = {"point": point, "tossed": False, "toss": (pc + np.array(r["toss_rel"])).round(4).tolist(),
                        "toss_at": now + max(0.0, opens - self.lead) + r["toss_after_s"]}
        return {"type": "act", "t": r["t"], "pos": pc.round(4).tolist(), "normal": r["normal"], "vel": r["vel"],
                "base": [round(float(me[0]), 4), round(float(me[1]), 4)]}
