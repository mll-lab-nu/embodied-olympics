"""tabletennis_g1's practice player (sport.toml [devworld.practice_player]; core/practice_player.py serves it).

A player program of its own, written for practice only: it is none of the official opponent's levels (sim/opponent.py)
and not the reference player (builtin_players.py, lowlevel/reference); it imports and copies nothing of either. It
runs in its own container next to a seat's practice service and plays one G1 of a practice world (opponent "practice_player")
through the player's interface only: its seat's observation (the whitelisted state fields and the camera PNG) and
/spec, acting through the joint layer (level low) every 2 control steps. No ground truth, no simulator import.

  perception  the orange ball in each tile of the 2 x 4 image (reddish orange: the table's yellow marks are excluded
              by colour), a ray per camera from /spec's pinhole model, the midpoint of the two rays; the samples of
              the current flight segment (since the last heard hit or bounce)
  flight      gravity + quadratic drag (the /spec figures), the start state fitted by Gauss-Newton; the table bounce
              with the /spec restitution; no spin model
  contact     after the bounce on its half: the first point behind its end line (y <= -1.42) that is 0.08-0.55 m
              high, else the top of the bounce if the ball dies over the table; planned once the flight towards it is
              seen, re-planned once after the bounce
  shot        a landing point on the far half (AIM_Y past the net, within about AIM_X of the centre line, seeded),
              the lowest arc that clears the net by 4 cm, the fastest forward speed whose blade speed is at most
              VP_CAP; the blade face and speed from /spec's contact law (the face along v_out - v_in)
  body        its own whole-body controller: an earlier checkpoint of the G1 striker study's training run
              (partner_body.npz = archive/20261020/local/g1-tt prototypes/tabletennis_g1/policies/n3_last.npz, the
              actor and its observation normaliser only, under its own key names; B9 73.4 % strict there, with the
              older fixed stance rule): an MLP 512-256-128 at 50 Hz from the robot's own proprioception and a racket
              command to 29 joint targets, played at the checkpoint's PD gains and run here by its own numpy code;
              commanded with a stance, a blade target and a strike time; between strokes a ready command at the
              stance
  serve       one serve (a central one), solved at start-up on its own flight model: the stance, the toss above the
              contact, the strike as the ball falls through the contact height, aimed 0.95 m past the net on the
              centre line (the soft stroke lands it shorter, inside the service zone: 70 of 70 legal in the strength
              games)

    Partner(spec, seat, seed=0).act(view) -> an act body or None     (core/local.py's player interface)

numpy + Pillow only."""
from __future__ import annotations

import base64
import io
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
BODY = os.path.join(HERE, "partner_body.npz")

DT = 0.01                          # control step (s)
EVERY = 2                          # its controller runs every 2 control steps (50 Hz)
G = 9.81
DRAG = 0.13                        # /spec ball: deceleration about 0.13 |v| v
R_BALL = 0.02
KEEP_Z, KEEP_XY = 0.90, 0.87       # /spec ball: a bounce keeps 90 % of the vertical, 87 % of the horizontal speed
E_N = 0.80                         # /spec blade: normal restitution
FACE = 0.0275                      # blade centre = ball centre - FACE x normal (ball radius + half the blade)
HALF_W, HALF_L, NET_TOP = 0.7625, 1.37, 0.1525
TW, TH = 480, 360                  # tile size (/spec cameras tile_px)
HOME = (-0.30, -1.52)              # /spec home (the pelvis)
TOSS_REST = 10                     # /spec serve toss_rest_s: the toss rests 0.1 s before it is projected

VP_CAP = 1.3                       # the blade speed it asks for at most (m/s)
AIM_X = 0.15                       # its returns land within about 0.15 m of the centre line ...
AIM_Y = (0.95, 1.15)               # ... 0.95-1.15 m past the net (deep, to the middle: playable, not a winner)
HIT_Y = -1.42                      # its contact: the first point behind this line after the bounce ...
HIT_Z = (0.08, 0.55)               # ... within this height
BACK_Y = -1.80                     # never further back than this
SERVE_HIT = (0.10, -1.45, 0.34)    # the serve: the contact of the falling toss,
SERVE_RISE, SERVE_DZ = 0.30, 0.10  # the toss 0.10 m above it rising 0.30 m,
SERVE_AIM = (0.0, 0.95)            # the second bounce it aims at (it lands shorter: the stroke is soft),
SERVE_CAP = 1.8                    # its blade speed at most
SETTLE = 1.6                       # s at the serve stance before the toss


# =========================================================================================== perception
class Lens:
    """A pinhole camera from /spec cameras[i] (position, forward, up, focal_px, principal_point_px)."""

    def __init__(self, c: dict):
        f = np.asarray(c["forward"], float)
        u = np.asarray(c["up"], float)
        self.o = np.asarray(c["position"], float)
        self.f, self.u = f / np.linalg.norm(f), u / np.linalg.norm(u)
        self.r = np.cross(self.f, self.u)
        self.k = float(c.get("focal_px") or 434.6)
        self.c = np.asarray(c.get("principal_point_px") or (TW / 2, TH / 2), float)

    def ray(self, px, py):
        d = self.k * self.f + (px - self.c[0]) * self.r - (py - self.c[1]) * self.u
        return self.o, d / np.linalg.norm(d)


def meet(a, b):
    """The midpoint of the shortest segment between rays a and b, and its length."""
    (p, d), (q, e) = a, b
    w = p - q
    A, B, C, D, E = d @ d, d @ e, e @ e, d @ w, e @ w
    den = A * C - B * B
    if abs(den) < 1e-9:
        return None, 9.0
    s, t = (B * E - C * D) / den, (A * E - B * D) / den
    x, y = p + s * d, q + t * e
    return (x + y) / 2, float(np.linalg.norm(x - y))


def orange(tile: np.ndarray) -> np.ndarray:
    """Reddish orange (the ball), not the yellow table marks (green close to red) nor skin, wood or grey."""
    r, g, b = (tile[..., i].astype(np.int32) for i in range(3))
    return (r >= 90) & (8 * b <= r) & (100 * g >= 45 * r) & (100 * g <= 80 * r)


def spots(img: np.ndarray, n_cams: int, n_cols: int) -> list[list]:
    """[column][camera] -> (px, py) of the ball in that tile, or None."""
    out = [[None] * n_cams for _ in range(n_cols)]
    for i in range(n_cams):
        for j in range(n_cols):
            m = orange(img[i * TH:(i + 1) * TH, j * TW:(j + 1) * TW])
            m[:18, :110] = False                      # the stamp
            ys, xs = np.nonzero(m)
            if not 0 < len(xs) <= 400:
                continue
            cy, cx = np.median(ys), np.median(xs)
            near = (np.abs(ys - cy) <= 7) & (np.abs(xs - cx) <= 7)
            if near.sum() >= 1:
                out[j][i] = (float(xs[near].mean()) + 0.5, float(ys[near].mean()) + 0.5)
    return out


# =========================================================================================== flight
def fly(p, v, t_end, dt=0.002, bounce=True, stop=None):
    """Positions and velocities every dt up to t_end (gravity, drag, the table bounce); stop(p, v) -> True ends early."""
    p, v = np.array(p, float), np.array(v, float)
    P, V, bounced = [p.copy()], [v.copy()], []
    for i in range(int(t_end / dt)):
        a = np.array([0.0, 0.0, -G]) - DRAG * np.linalg.norm(v) * v
        v = v + a * dt
        p = p + v * dt
        if bounce and p[2] < R_BALL and v[2] < 0 and abs(p[0]) <= HALF_W and abs(p[1]) <= HALF_L:
            p[2] = 2 * R_BALL - p[2]
            v = np.array([v[0] * KEEP_XY, v[1] * KEEP_XY, -v[2] * KEEP_Z])
            bounced.append(i + 1)
        P.append(p.copy())
        V.append(v.copy())
        if stop is not None and stop(p, v):
            break
    return np.array(P), np.array(V), bounced


def fit(samples):
    """(t0, p0, v0) of a flight segment [(t, xyz), ...] (no bounce inside): a parabola, then Gauss-Newton on drag."""
    t = np.array([s[0] for s in samples], float)
    X = np.array([s[1] for s in samples], float)
    t0 = t[0]
    tau = t - t0
    A = np.stack([np.ones_like(tau), tau], 1)
    p0, v0 = np.zeros(3), np.zeros(3)
    for ax in range(3):
        y = X[:, ax] + (0.5 * G * tau ** 2 if ax == 2 else 0.0)
        p0[ax], v0[ax] = np.linalg.lstsq(A, y, rcond=None)[0]
    th = np.r_[p0, v0]

    def resid(th):
        P, _, _ = fly(th[:3], th[3:], tau[-1] + 0.004, dt=0.002, bounce=False)
        idx = np.clip(np.round(tau / 0.002).astype(int), 0, len(P) - 1)
        return (P[idx] - X).ravel()
    for _ in range(3):
        r0 = resid(th)
        J = np.zeros((r0.size, 6))
        for j in range(6):
            d = np.zeros(6)
            d[j] = 1e-4
            J[:, j] = (resid(th + d) - r0) / 1e-4
        step = np.linalg.lstsq(J, -r0, rcond=None)[0]
        th = th + step
        if np.linalg.norm(step) < 1e-5:
            break
    return t0, th[:3], th[3:]


def _land(p, v):
    """(the landing (x, y) beyond the net, the ball's height over the net) of a flight from p with velocity v."""
    P, V, _ = fly(p, v, 1.6, dt=0.003, bounce=False, stop=lambda q, w: q[2] < R_BALL and w[2] < 0)
    ys = P[:, 1]
    net_z = None
    cross = np.flatnonzero((ys[:-1] < 0) & (ys[1:] >= 0))
    if len(cross):
        net_z = float(P[cross[0], 2])
    end = P[-1]
    if end[2] > R_BALL + 0.01 or end[1] <= 0:
        return None, net_z
    return end[:2], net_z


def outgoing(p, target, vy):
    """The lowest-arc outgoing velocity from p with forward speed vy that lands at target (x, y on the far half)
    clearing the net by 4 cm; None if there is none."""
    vx = (target[0] - p[0]) * vy / max(0.3, target[1] - p[1])
    lo = hi = None
    prev = -1.6
    for vz in np.arange(-1.5, 3.01, 0.15):            # from low to high: the first arc that reaches the target
        land, _ = _land(p, np.array([vx, vy, vz]))
        if land is not None and land[1] >= target[1]:
            lo, hi = prev, vz
            break
        prev = vz
    if hi is None:
        return None
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        land, _ = _land(p, np.array([vx, vy, mid]))
        lo, hi = (mid, hi) if land is None or land[1] < target[1] else (lo, mid)
    v = np.array([vx, vy, hi])
    land, net_z = _land(p, v)
    if land is not None and net_z is not None and net_z > NET_TOP + R_BALL + 0.04:
        return v
    return None


def blade(v_in, v_out):
    """The blade face n (along v_out - v_in) and its speed s along n that turn v_in into v_out under /spec's normal
    restitution (the tangential part kept)."""
    n = np.asarray(v_out, float) - np.asarray(v_in, float)
    n = n / np.linalg.norm(n)
    s = (float(np.dot(v_out, n)) + E_N * float(np.dot(v_in, n))) / (1.0 + E_N)
    return n, s


def bounces(p, v):
    """(first bounce (x, y), second bounce (x, y), height over the net) of a serve from p with velocity v, or None."""
    P, _, b = fly(p, v, 2.0, dt=0.003, stop=lambda q, w: q[1] > HALF_L + 0.1 or q[2] < -0.2)
    if len(b) < 2:
        return None
    cross = np.flatnonzero((P[:-1, 1] < 0) & (P[1:, 1] >= 0))
    return P[b[0], :2], P[b[1], :2], float(P[cross[0], 2]) if len(cross) else 0.0


# =========================================================================================== its body
class Body:
    """Its whole-body controller (partner_body.npz): an MLP from the robot's own state and a racket command
    {base (the pelvis target), p (the blade centre at the strike), v (its velocity), n (its face), t (the strike's
    game time), rest} to 29 joint targets and PD gains, every 20 ms."""

    def __init__(self, path=BODY):
        z = np.load(path)
        self.mu = z["obs_mean"].astype(np.float64)
        self.sd = np.sqrt(z["obs_var"].astype(np.float64) + 1e-6)
        self.layers = [(z[f"w{i}"].astype(np.float64), z[f"b{i}"].astype(np.float64)) for i in range(int(z["n_layers"]))]
        self.q_mid, self.q_span = z["q_mid"].astype(np.float64), z["q_span"].astype(np.float64)
        self.kp, self.kd = z["kp"].astype(np.float64), z["kd"].astype(np.float64)
        self.pad = z["ready_pad"].astype(np.float64)          # the ready blade, relative to the pelvis
        self.gap = float(z["stance_gap"])                     # the pelvis at least this far behind the end line
        self.dx = float(z["stance_dx"])                       # forehand: the pelvis this far left of the blade
        self.prev = np.zeros(len(self.q_mid))

    def reset(self):
        self.prev = np.zeros(len(self.q_mid))

    def stance(self, p, pelvis):
        """Where the pelvis stands for a blade target p."""
        x = p[0] - self.dx if p[0] - pelvis[0] > -0.12 else p[0] + 0.02
        return np.array([x, min(p[1] - 0.42, -HALF_L - self.gap)])

    def ready(self, base, t):
        """Stand ready at base: a still blade at the ready pad, always 0.6 s ahead."""
        base = np.asarray(base, float)
        return {"base": base, "p": np.r_[base + self.pad[:2], self.pad[2]], "v": np.zeros(3),
                "n": np.array([0.0, 1.0, 0.0]), "t": t + 0.6, "rest": 0.0}

    def __call__(self, st, cmd, t):
        imu, pel = st["imu"], st["pelvis"]
        w, x, y, z = (float(a) for a in imu["quat"])
        head = np.array([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)])
        head /= np.linalg.norm(head) + 1e-6
        base = np.asarray(pel["pos"], float)[:2]
        o = np.concatenate([np.asarray(imu["gyro"], float), np.asarray(imu["gravity"], float), head,
                            np.asarray(cmd["base"], float) - base, np.asarray(cmd["p"], float) - np.r_[base, 0.0],
                            np.asarray(cmd["v"], float), np.asarray(cmd["n"], float),
                            [min(max(float(cmd["t"]) - t, 0.0), 2.0), float(cmd["rest"])], base,
                            np.asarray(st["q"], float) - self.q_mid, np.asarray(st["qd"], float), self.prev])
        h = np.clip((o - self.mu) / self.sd, -10.0, 10.0)
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i + 1 < len(self.layers):
                h = np.where(h > 0, h, np.exp(np.minimum(h, 0.0)) - 1.0)
        self.prev = h
        return self.q_mid + self.q_span * np.clip(h, -6.0, 6.0)


# =========================================================================================== the player
class Partner:
    def __init__(self, spec: dict, seat: str, seed: int = 0):
        self.lenses = [Lens(c) for c in spec["cameras"]]
        self.home = np.asarray(spec.get("home") or HOME, float)
        self.rng = np.random.default_rng(int(seed) * 7919 + (1 if seat == "B" else 0))
        self.body = Body()
        self.cmd = None                       # the racket command in force (None: ready at self.rest)
        self.rest = self.home.copy()
        self.k_last = None                    # the step of its last joints act
        self.point = None
        self.ball = None                      # the ball it is playing: {key, samples, plans, seg}
        self.srv = None
        self.serve = self._serve_plan()
        self.log: list = []                   # its decisions (diagnostics only)

    # ------------------------------------------------------------------ the serve, solved once
    def _serve_plan(self):
        hit = np.array(SERVE_HIT, float)
        toss = hit + np.array([0.0, 0.0, SERVE_DZ])
        lo, hi = 0.5, 5.0                              # the toss speed whose top is SERVE_RISE above the toss point
        for _ in range(30):
            vz = (lo + hi) / 2
            P, _, _ = fly(toss, [0, 0, vz], 1.2, bounce=False, stop=lambda q, w: w[2] < 0)
            lo, hi = (vz, hi) if P[-1, 2] - toss[2] < SERVE_RISE else (lo, vz)
        P, V, _ = fly(toss, [0, 0, vz], 2.0, dt=0.001, bounce=False, stop=lambda q, w: w[2] < 0 and q[2] <= hit[2])
        t_fall, p_hit, v_in = (len(P) - 1) * 0.001, P[-1], V[-1]
        best = None
        for vy in np.arange(2.0, 5.01, 0.2):
            for vz in np.arange(-2.0, 2.01, 0.2):
                v = np.array([(SERVE_AIM[0] - p_hit[0]) / 1.0, vy, vz])
                bb = bounces(p_hit, v)
                if bb is None:
                    continue
                b1, b2, over = bb
                if not (-1.2 < b1[1] < -0.2 and 0.4 < b2[1] < 1.2) or over < NET_TOP + R_BALL + 0.03:
                    continue
                n, s = blade(v_in, v)
                miss = abs(b2[1] - SERVE_AIM[1]) + abs(b2[0] - SERVE_AIM[0])
                if n[1] > 0.2 and s <= SERVE_CAP and (best is None or miss < best[2]):
                    best = (n, s, miss)
        if best is None:
            return None
        n, s = best[:2]
        p = p_hit - FACE * n
        return {"t_fall": t_fall, "p": p, "n": n, "v": s * n, "stance": self.body.stance(p, self.home),
                "toss": {"type": "toss", "pos": [round(float(x), 4) for x in toss], "height": SERVE_RISE}}

    def _serving(self, st, k):
        sv = st.get("serve") or {}
        pt = st.get("point")
        if self.srv is None or self.srv["point"] != pt:
            self.srv = {"point": pt, "since": None, "tossed": False, "struck": False}
        S, plan = self.srv, self.serve
        if plan is None:
            return None
        phase = sv.get("phase")
        if phase in ("waiting", "open") and not S["tossed"]:
            self.rest = plan["stance"]
            if S["since"] is None:
                S["since"] = k
            if phase != "open":
                return None
            pel = np.asarray(st["pelvis"]["pos"][:2], float)
            settled = (k - S["since"]) * DT >= SETTLE and np.max(np.abs(pel - plan["stance"])) < 0.06
            late = float(sv.get("deadline_in_s") or 5.0) < 1.2
            if settled or late:
                S["tossed"] = True
                return dict(plan["toss"])
            return None
        toss = sv.get("toss")
        if toss and not S["struck"]:
            S["struck"] = True
            k_hit = int(toss["projected_at_step"]) + int(round(plan["t_fall"] / DT))
            self.cmd = {"base": plan["stance"], "p": plan["p"], "v": plan["v"], "n": plan["n"], "t": k_hit * DT,
                        "rest": 0.0}
            self.rest = self.home.copy()
        return None

    # ------------------------------------------------------------------ perception
    def _ball(self, st):
        """The ball it is playing (a new one at every hit) and the start of its current flight segment (game time)."""
        k = int(st["step"])
        played = k * DT - float(st.get("t_since_played") or 0.0)
        key = (st.get("point"), round(played, 2))
        if self.ball is None or self.ball["key"] != key:
            self.ball = {"key": key, "samples": [], "plans": 0, "seg": played, "bounced": False, "pc": None}
        B = self.ball
        heard = st.get("heard") or []
        start = played
        for h in heard:
            if h.get("event") in ("bounce on the opponent's half", "bounce on your half", "opponent hit"):
                start = max(start, played + float(h.get("t") or 0.0))
            if h.get("event") == "bounce on your half":
                B["bounced"] = True
        if start > B["seg"] + 1e-6:
            B["seg"] = start
            B["samples"] = [s for s in B["samples"] if s[0] > start + 0.012]
        return B

    def _see(self, ob, B):
        png = ob.get("image_png_b64")
        steps = ob.get("view_steps") or []
        if not png or not steps:
            return
        img = np.asarray(Image.open(io.BytesIO(base64.b64decode(png))).convert("RGB"))
        seen = spots(img, len(self.lenses), len(steps))
        for j, ks in enumerate(steps):
            if ks is None or any(x is None for x in seen[j]):
                continue
            t = float(ks) * DT
            if t <= B["seg"] + 0.012 or any(abs(t - s[0]) < 1e-6 for s in B["samples"]):
                continue
            X, gap = meet(*[L.ray(*uv) for L, uv in zip(self.lenses, seen[j])])
            if X is None or gap > 0.04 or not (-0.1 < X[2] < 2.0 and abs(X[1]) < 3.2 and abs(X[0]) < 2.0):
                continue
            B["samples"].append((t, X))
        B["samples"].sort(key=lambda s: s[0])

    # ------------------------------------------------------------------ a return
    def _contact(self, t0, p0, v0, bounced):
        P, V, b = fly(p0, v0, 1.6, dt=0.002)
        if bounced:
            i0 = 0
        else:
            own = [i for i in b if P[i, 1] < 0]
            if not own:
                return None
            i0 = own[0]
        later = [i for i in b if i > i0]
        end = later[0] if later else len(P)
        top = None
        for i in range(i0 + 1, end):
            y, z = P[i, 1], P[i, 2]
            if y < BACK_Y:
                break
            if y <= HIT_Y and HIT_Z[0] <= z <= HIT_Z[1] and abs(P[i, 0]) <= 1.0:
                return t0 + i * 0.002, P[i], V[i]
            if y > HIT_Y and z >= 0.12 and V[i, 2] <= 0 and top is None:
                top = i                                    # the top of the bounce over the table
        if top is not None and P[top, 2] <= HIT_Z[1]:
            return t0 + top * 0.002, P[top], V[top]
        return None

    def _plan(self, st, B, k):
        n = len(B["samples"])
        if n < 4 or B["plans"] >= 2 or (B["plans"] == 1 and not B["bounced"]):
            return
        t0, p0, v0 = fit(B["samples"][-10:])
        if not B["bounced"] and v0[1] >= 0:
            return
        c = self._contact(t0, p0, v0, B["bounced"])
        if c is None:
            return
        tc, pc, vin = c
        if tc - k * DT < 0.06:
            return
        if B["pc"] is not None and np.linalg.norm(pc - B["pc"]) < 0.03:
            B["plans"] += 1
            return
        side = self.rng.choice([-1.0, 0.0, 1.0])        # near the middle, deep (AIM_X, AIM_Y)
        target = (float(np.clip(side * AIM_X + self.rng.normal(0, 0.06), -0.5, 0.5)), float(self.rng.uniform(*AIM_Y)))
        best = None
        for vy in (5.5, 5.0, 4.5, 4.0, 3.5):
            vout = outgoing(pc, target, vy)
            if vout is None:
                continue
            nrm, s = blade(vin, vout)
            if best is None or s < best[1]:
                best = (nrm, s)
            if s <= VP_CAP:
                best = (nrm, s)
                break
        if best is None:
            return
        nrm, s = best
        s = float(np.clip(s, 0.0, VP_CAP))
        p = pc - FACE * nrm
        pel = np.asarray(st["pelvis"]["pos"][:2], float)
        base = self.body.stance(p, pel)
        self.cmd = {"base": base, "p": p, "v": s * nrm, "n": nrm, "t": round(tc / DT) * DT, "rest": 0.0}
        self.rest = np.array([float(np.clip(base[0], -0.6, 0.4)), self.home[1]])
        B["plans"] += 1
        B["pc"] = pc
        self.log.append({"k": k, "n": n, "tc": round(tc, 3), "pc": np.round(pc, 3).tolist(),
                         "vp": round(s, 2), "bounced": B["bounced"]})

    # ------------------------------------------------------------------ one decision
    def _joints(self, st, k):
        c = self.cmd
        if c is not None and k * DT > c["t"] + 0.04:
            self.cmd = c = None
        if c is None:
            c = self.body.ready(self.rest, k * DT)
        q = self.body(st, c, k * DT)
        self.k_last = k
        return {"type": "joints", "q": [round(float(x), 5) for x in q],
                "kp": [round(float(x), 3) for x in self.body.kp], "kd": [round(float(x), 3) for x in self.body.kd]}

    def act(self, view):
        st, ob = view.get("state") or {}, view.get("observation") or {}
        if st.get("world") not in (None, "running") or st.get("step") is None or "q" not in st:
            return None
        k = int(st["step"])
        if st.get("point") != self.point:              # each point: home, a fresh controller memory
            self.point = st.get("point")
            self.cmd, self.rest, self.srv, self.ball = None, self.home.copy(), None, None
            self.body.reset()
        rob = st.get("robot") or {}
        if rob.get("fallen") or rob.get("reflex"):
            return None
        incoming = st.get("ball_state") == "coming to you" and bool(st.get("ball_in_play"))
        if st.get("you_serve") and (st.get("serve") or {}).get("server") == "you" and not incoming:
            toss = self._serving(st, k)
            if toss is not None:
                return toss
        elif incoming:
            B = self._ball(st)
            self._see(ob, B)
            self._plan(st, B, k)
        if self.k_last is not None and 0 <= k - self.k_last < EVERY:
            return None                                 # its controller's 50 Hz
        return self._joints(st, k)

    def review(self, reply):
        return "practice player", "practice player: same policy"
