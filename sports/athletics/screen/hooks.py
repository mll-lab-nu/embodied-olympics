"""athletics' step-4 screening hooks (tools/screen/README.md), 100 m at the high level (Agent as Athlete): the built-in
Reference on the platform's running policy, its truth twin, simple baselines and the capability-sensitivity variants.
hooks_110mh.py reuses these classes for the 110 m hurdles at the low level (Agent as Robotics Engineer).

Variants (one robot alone in lane 4; a meeting of four races, the Reference withdraws once it has a valid time):
  reference        builtin_players.Reference unchanged: lane keeping from the head camera and the IMUs, run at 4 m/s
  reference_truth  the same program with its perception replaced by the true state: the lane offset is the pelvis's
                   true distance from the lane's centre line (no images); for the hurdles also the true distance to the
                   next standing hurdle (screening only: augment_view hands the player the match)
  reference_rep    a replica: the forward command 3.999 m/s instead of 4 (the noise floor of the simulation)
  stand            never commands (the robot stands; no result)
  random           builtin_players.Random (random run commands)
  blind            runs at 4 m/s and holds its start heading from the pelvis IMU, no camera (no lane keeping)
  slow             the Reference at 2.0 m/s (a control: a competent but slow program, not gated)
  a1_coarse4/16    A1 (where am I): the head camera's image block-averaged over 4 x 4 / 16 x 16 pixels
  a4_hold2/6       A4 (real time): a new decision only every 2nd / 6th observation (10 / 30 control steps), the
                   last command held in between (the start too: the reaction to the gun is as late)
Score: `point_share` = the sport's continuous score `performance` (race distance / best valid time, m/s; 0 without a
valid finish); `won` = a valid finish (the solo success line)."""
from __future__ import annotations

import base64
import io
import math

import numpy as np

import builtin_players as bp

FORMAT = "100m"
ACTION_LEVEL = "high"
LEVELS = [None]                               # a solo format without opponent levels (as basketball3x3)
REFERENCE = "reference"
REFERENCE_TRUTH = "reference_truth"
REPLICAS = ["reference_rep"]
BASELINES = ["stand", "random", "blind"]
CONTROLS = ["slow"]                           # a competent simple program: it finishes, slower (reported, not gated)
NECESSITY = ["stand"]                         # without the core skill (run) the robot never leaves the start
SENSITIVITY = {"A1": ["a1_coarse4", "a1_coarse16"], "A4": ["a4_hold2", "a4_hold6"]}
TRUTH = [REFERENCE_TRUTH, "blind", "stand", "random"]
NO_IMAGES = set(TRUTH)
VARIANTS = ([REFERENCE, REFERENCE_TRUTH] + REPLICAS + BASELINES + CONTROLS
            + [v for vs in SENSITIVITY.values() for v in vs])
COARSE = {"a1_coarse4": 4, "a1_coarse16": 16}
HOLD = {"a4_hold2": 2, "a4_hold6": 6}


def coarse(view, n):
    """The view with its head-camera image block-averaged over n x n pixels (same size, re-encoded)."""
    img = bp._image(view)
    if img is None:
        return view
    from PIL import Image
    H, W = img.shape[:2]
    h, w = H // n, W // n
    small = img[:h * n, :w * n].reshape(h, n, w, n, 3).mean(axis=(1, 3))
    big = np.repeat(np.repeat(small, n, axis=0), n, axis=1)
    out = np.zeros_like(img)
    out[:h * n, :w * n] = np.clip(big, 0, 255).astype(np.uint8)
    out[h * n:, :] = out[h * n - 1:h * n, :]
    out[:, w * n:] = out[:, w * n - 1:w * n]
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG")
    obs = dict(view.get("observation") or {}, image_png_b64=base64.b64encode(buf.getvalue()).decode())
    return dict(view, observation=obs)


def true_pose(m, seat):
    """(x, y offset from the lane's centre, left +) of the seat's pelvis, from the world (screening only)."""
    w = m.w
    r = w.runner(m.cfg.side_of(seat))
    return float(w.d.qpos[r.rq]), float(w.d.qpos[r.rq + 1]) - r.y0, r


class TrueSight:
    """The 110 m hurdles' BAR input from the true state: the pelvis's distance to the next standing hurdle of its lane
    (knocked ones skipped, as bp.HurdleSight and the skill's training), clipped to [-1, 3] m."""

    def __init__(self, spec):
        self.h = float(spec.get("hurdle_height_m") or 0.0)
        self.m = self.seat = None

    def see(self, *a, **k):
        return None

    def bar(self, state, vx, lead=bp.CONTROL_DT):
        x, _, r = true_pose(self.m, self.seat)
        w = self.m.w
        for i, h in enumerate(w.hurdles[r.lane]):
            if h["x"] - x > -bp.HurdleSight.PASS_M and abs(float(w.d.qpos[h["q"]])) < 0.3:
                return [min(max(h["x"] - x, -1.0), 3.0), self.h]
        return [3.0, self.h]


class Variant(bp.Reference):
    """The Reference with one change (the variant)."""

    def __init__(self, spec, seat, seed, variant):
        super().__init__(spec, seat, seed)
        self.variant = variant
        self.m = None                                # the match (truth variants only, augment_view)
        self.n_obs = 0
        if variant == "reference_rep":
            self.vx = self.vx - 0.001
        if variant == "slow":
            self.vx = 2.0

    def act(self, view):
        v = self.variant
        if v in COARSE:
            view = coarse(view, COARSE[v])
        if v in HOLD:
            self.n_obs += 1
            if (self.n_obs - 1) % HOLD[v]:
                st = view["state"]
                if bp.banked(st) and (st.get("you") or {}).get("status") in ("marks", "running"):
                    return {"type": "withdraw"}
                return None
        return super().act(view)

    def steer(self, view):
        if self.variant == REFERENCE_TRUTH and self.m is not None:
            _, off, _ = true_pose(self.m, self.seat)
            self.offset = off - bp.CAM_LEFT          # the Reference's offset is the camera's (2.5 cm left of the torso)
            if self.sight is not None and not isinstance(self.sight, TrueSight):
                self.sight = TrueSight(self.spec)
            if isinstance(self.sight, TrueSight):
                self.sight.m, self.sight.seat = self.m, self.seat
        return super().steer(view)


class Blind(bp.Reference):
    """Runs at 4 m/s holding its start heading from the pelvis IMU; never looks at the camera."""

    def steer(self, view):
        rob = view["state"].get("robot") or {}
        imu = rob.get("imu_pelvis") or {}
        wz = -bp.K_YAW * bp._yaw(imu.get("quat_wxyz", [1, 0, 0, 0])) - bp.K_GYRO * float(imu.get("gyro", [0, 0, 0])[2])
        return {"type": "run", "vx": self.vx, "vy": 0.0, "wz": round(float(np.clip(wz, -bp.WZ_MAX, bp.WZ_MAX)), 4)}


def make_player(variant, spec, seat, seed, delay, opts):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    if variant == "stand":
        p = bp.Stand(spec, seat, seed)
    elif variant == "random":
        p = bp.Random(spec, seat, seed)
    elif variant == "blind":
        p = Blind(spec, seat, seed)
    else:
        p = Variant(spec, seat, seed, variant)
    p.variant = variant
    return p


def augment_view(view, m, seat, player):
    if getattr(player, "variant", None) == REFERENCE_TRUTH:
        player.m = m


def wants_images(player, m, seat):
    return getattr(player, "variant", None) not in NO_IMAGES


def summary(res, players):
    ff = res.get("final_fields") or {}
    races = ff.get("results") or []
    me = [r.get("A") or {} for r in races]
    best = (ff.get("best_time") or {}).get("A")
    dist = 110.0 if ff.get("event") == "110mh" else 100.0
    perf = 0.0 if best is None else dist / float(best)
    run = [x for x in me if x.get("reason") != "withdrew"]     # races it ran (not the ones it left once banked)
    st = [x.get("status") for x in run]
    falls = sum(1 for x in run if str(x.get("reason") or "").startswith("down for"))
    return {"won": best is not None, "point_share": round(perf, 6), "scores": [int(best is not None), int(best is None)],
            "best_time": best, "progress_m": max([float(x.get("progress_m") or 0.0) for x in me] or [0.0]),
            "statuses": st,
            "report": {"races finished": [st.count("finished"), len(run)],
                       "races disqualified": [st.count("dq"), len(run)],
                       "races down (fell, 10 s)": [falls, len(run)]}}
