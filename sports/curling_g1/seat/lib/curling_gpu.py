"""curling_gpu: the match's delivery and sheet on the GPU, batched with the official twin of your G1 (bodies/gpu/twin.py).
An optional Engineer tool: the twin alone (/opt/robot/g1_twin.xml) is your robot without a stone; this module adds the
stone with its floating grip, the hold, the ice's friction, the push, the release, the delivery's faults, the stone's
path on the sheet with the other stones, and the end's score, each read from the simulator's own files (slide.json and
curling_twin.xml: the delivery; curling.py: the sheet), so the numbers are the match's.

Run it with the kit's Python (/opt/train/bin/python):

    import sys; sys.path.insert(0, "/opt/robot/lib")
    import curling_gpu as CG                      # torch first (the kit's import-order rule), then warp
    tw = CG.CurlingTwin(num_envs=4096)            # /opt/robot/curling_twin.xml, /opt/robot/g1_chain.json, the device below
    lay = CG.LayoutSampler(device=tw.dev, seed=0).sample(4096, red=(0, 5))     # stones at rest on the sheet
    tw.sheet.place(None, lay["x"], lay["y"], lay["team"], lay["alive"])
    tw.reset(accel=CG.push_rows(2.8), angle=0.5, release_s=3.1, k0=0)          # one delivery per world
    st = tw.step(rows, qd=qd, tau=tau)            # one 10 ms control step (a 20 ms plan row is two: plan_steps())
    tw.ev["fault"], tw.ev["released"], tw.ev["x"], tw.ev["speed"], tw.ev["omega"], tw.ev["spin"]
    tw.sheet.ev["removed"], tw.sheet.score()      # after a delivery ends without a fault: the stone's path to rest

What runs as in the match, per world (the delivery: sports/curling_g1/delivery.py Delivery.run, the same as
/opt/robot/lib/slide.py; the sheet: curling.py Sheet.throw_rules, Match._throw):
  * the world: curling_twin.xml is the delivery's model (the ice, your G1 with its palm pad, the stone with its running
    band and floating grip, the hold weld) and its keyframe start; reset() turns robot and stone about the hack point by
    the delivery angle and moves them start_x along the hack, at rest;
  * the robot: the match's execution chain (g1_chain.json): the 17 upper-body joints by your rows, the legs at the
    platform's lock; before your plan starts (k0) the body holds the pose's targets with its hold gains and gravity
    compensation, as the match does; a plan without gains gets the platform's;
  * the ice: Coulomb friction F = -mu N v_t / max(|v_t|, v_eps) at every slider contact (the soles, the palm pad, the
    stone's band; mu each geom's friction[0], N the contact's normal force from MuJoCo Warp's last step), summed per
    body into xfrc_applied, as the match's IceFriction;
  * the push: your accel rows (one per 20 ms from t = 0) push every body of robot and stone alike (m_body x a along the
    delivery angle);
  * the release at your release_s (the first 1 ms step at or after it) or by release(ids) at the next physics step: the
    hold weld opens; the stone's state there (x, y, vx, vy, its yaw rate) and the spin rule (|omega| >= 0.5 rad/s is a
    spin, w = +-pi/2 rad/s; else no spin: the match curls it a random way, here from the twin's generator);
  * the faults (FAULTS): a fall before the release (the pelvis 0.10 m lower, the torso 15 deg off in roll or pitch, or a
    robot geom other than the soles and the pad on the ice, checked every 10 ms), the stone's front edge at the near
    hog line still held, the stone stopped still held, the stone faster than 3.35 m/s at the release, a robot touch of
    the moving stone in the after_s (1 s) after the release; the delivery ends there (done);
  * the sheet (Sheet): when a delivery ends without a fault, its stone goes onto that world's sheet at its release state
    and everything runs to rest in one Warp thread per world (float64, the match's operation order): FCV1's ice (the
    deceleration a(v) x kd, the curl, the spin's decay), stone-stone impulses (restitution 1, friction 0.2), the side and
    back lines, the far hog line (a delivered stone short of it is removed unless it struck a stone), the five-rock rule
    when fgz is set; score() is curling.score_end.

What is not the match (parity: seat/curling_parity.py; the numbers are in your task's instructions):
  * float32 and MuJoCo Warp for the delivery instead of float64 MuJoCo C: single deliveries agree closely, an impact
    (a fall, a touch) can come out differently; the joint sensing noise is drawn from torch's generator;
  * the ice does not collide with the stone's granite and handle (curling_twin.xml: the ice's contype 0): the match's
    stone touches the ice only with its running band unless a fall tips it, and MuJoCo Warp's plane-cylinder test
    reports false contacts for the upright granite;
  * the contact filter is fixed when MuJoCo Warp builds the model, so the handle keeps ignoring the holding hand's link
    after the release (the match gives it the hand's bit there): the handle probe of curling_twin.xml, a mocap copy of
    the handle's geoms that only the hand's link hits, follows a released stone, so a touch is still a contact (it
    pushes your hand like the handle, but does not push the stone back);
  * no referee, no match clock, no turns and no other robot: the other team's stones are placed (Sheet.place,
    LayoutSampler); the hidden ice scale kd is yours to set (Sheet.kd; the match draws it from curling.KD_RANGE).

LayoutSampler: stones at rest in play for each world (counts per team, the area, the share in the house: every range
is an argument), apart from each other, and kd from curling.KD_RANGE. execution_scatter(): the match's execution
scatter of a deliver command (curling.PLAYER_NOISE on the push speed and the angle). plan_steps(): one 20 ms plan row as
the match passes it (two 10 ms rows: half way, then the row; the slope as the velocity target).
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEAT = os.path.dirname(HERE)                       # /opt/robot in the seat; sports/curling_g1/seat in a checkout
for _p in (HERE, os.path.dirname(SEAT), os.path.abspath(os.path.join(SEAT, "..", "..", ".."))):
    # the seat: curling.py and bodies/gpu in /opt/robot/lib; a checkout: the sport directory (curling.py) and the
    # repository root (bodies/gpu)
    if (os.path.isfile(os.path.join(_p, "curling.py")) or os.path.isdir(os.path.join(_p, "bodies", "gpu"))) \
            and _p not in sys.path:
        sys.path.append(_p)

from bodies.gpu import twin as T  # noqa: E402  (torch, torch._dynamo, then warp / mujoco_warp: keep this first)

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

import curling as C  # noqa: E402

wp.init()

MODEL = os.path.join(SEAT, "curling_twin.xml")
CHAIN = os.path.join(SEAT, "g1_chain.json")
K = json.load(open(os.path.join(SEAT, "slide.json")))
DT = float(K["dt_s"])                               # 1 ms
ROW_STEPS = int(round(float(K["row_dt_s"]) / DT))   # 20 physics steps per push row and per plan row
HOG_NEAR = float(K["hog_line_y_m"])
STONE_R = float(K["stone_radius_m"])
FAULTS = ("none", "fall", "hog", "no_release", "fast", "touch")   # ev["fault"] codes (slide.json faults)
NONE, FALL, HOG, NO_RELEASE, FAST, TOUCH = range(6)
REMOVED = ("in play", "side line", "back line", "hog line", "free guard zone")   # Sheet.ev["removed"] codes
CAP = 2 * C.N_STONES                                # stones per sheet; stone ids 0..CAP-1 (team t: t*N_STONES + i)
PROBE = "handle_probe"
PROBE_PARK = (0.0, -20.0, -5.0)
NEVER = 1 << 40

# FCV1, as curling.py writes it out (accel(), Sheet._step): checked against the match's own code at import (_check)
FCV1 = {"a1": 0.00200985, "a2": 0.06385782, "a3": 0.00626286, "curl": 0.00820, "curl_exp": -0.8, "spin_decay": 0.025,
        "v_floor": 0.001}


def _check():
    """FCV1's numbers here are curling.py's: one step of the match's Sheet against the same step written with FCV1."""
    for v in (0.05, 0.7, 2.3, 3.9):
        a = -(FCV1["a1"] / (v + FCV1["a2"]) + FCV1["a3"]) * C.G
        if a != C.accel(v):
            raise RuntimeError("curling_gpu.FCV1 is not curling.accel")
    sh = C.Sheet(0.93)
    sh.stones = [{"id": 0, "team": 0, "x": 0.1, "y": 20.0, "vx": 0.3, "vy": 2.1, "w": 1.2, "a": 0.0}]
    s = dict(sh.stones[0])
    sh._step(list(sh.stones), {"collisions": 0, "removed": []}, set())
    v = math.hypot(s["vx"], s["vy"])
    nv = v + C.accel(v) * 0.93 * C.DT
    yaw = FCV1["curl"] * v ** FCV1["curl_exp"] * C.DT
    ex, ey = s["vx"] / v, s["vy"] / v
    lon, tr = nv * math.cos(yaw), nv * math.sin(yaw)
    vx, vy = lon * ex - tr * ey, lon * ey + tr * ex
    w = s["w"] - FCV1["spin_decay"] / max(v, FCV1["v_floor"]) * C.DT
    got = sh.stones[0]
    if (got["vx"], got["vy"], got["w"], got["x"]) != (vx, vy, w, s["x"] + vx * C.DT):
        raise RuntimeError("curling_gpu.FCV1 is not curling.Sheet._step")


_check()


# ---------------------------------------------------------------------------------------------- the sheet
@wp.kernel
def _sheet_kernel(go: wp.array(dtype=wp.int32), n: wp.array(dtype=wp.int32), new_id: wp.array(dtype=wp.int32),
                  fgz: wp.array(dtype=wp.int32), kd: wp.array(dtype=wp.float64), max_t: wp.float64,
                  P: wp.array(dtype=wp.float64),
                  x: wp.array2d(dtype=wp.float64), y: wp.array2d(dtype=wp.float64),
                  vx: wp.array2d(dtype=wp.float64), vy: wp.array2d(dtype=wp.float64),
                  w: wp.array2d(dtype=wp.float64), a: wp.array2d(dtype=wp.float64),
                  team: wp.array2d(dtype=wp.int32), sid: wp.array2d(dtype=wp.int32),
                  bx: wp.array2d(dtype=wp.float64), by: wp.array2d(dtype=wp.float64),
                  bvx: wp.array2d(dtype=wp.float64), bvy: wp.array2d(dtype=wp.float64),
                  bw: wp.array2d(dtype=wp.float64), ba: wp.array2d(dtype=wp.float64),
                  bteam: wp.array2d(dtype=wp.int32), bsid: wp.array2d(dtype=wp.int32),
                  mov: wp.array2d(dtype=wp.int32), done: wp.array2d(dtype=wp.int32),
                  touched: wp.array2d(dtype=wp.int32), guard: wp.array2d(dtype=wp.int32),
                  collisions: wp.array(dtype=wp.int32), removed: wp.array2d(dtype=wp.int32),
                  struck: wp.array(dtype=wp.int32), fgz_violation: wp.array(dtype=wp.int32),
                  steps: wp.array(dtype=wp.int32)):
    """curling.Sheet.throw_rules for one world (a thread): the delivered stone is already the last of the n stones;
    Sheet._run / _step / _collide in the same order of operations, then throw_from's far hog line and throw_rules'
    five-rock rule."""
    i = wp.tid()
    if go[i] == 0:
        return
    dt = P[0]
    R = P[1]
    mass = P[2]
    inertia = P[3]
    rest = P[4]
    fric = P[5]
    half_w = P[6]
    back_y = P[7]
    a1 = P[8]
    a2 = P[9]
    a3 = P[10]
    g = P[11]
    curl = P[12]
    curl_exp = P[13]
    decay = P[14]
    v_floor = P[15]
    hog_y = P[16]
    tee_y = P[17]
    house = P[18]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    tiny = wp.float64(1e-12)
    cap = x.shape[1]
    cnt = n[i]
    nid = new_id[i]
    me = team[i, cnt - 1]
    # throw_rules: the opposition's guards in the free guard zone, and the sheet before the throw
    for j in range(cap):
        guard[i, j] = 0
    if fgz[i] != 0:
        for j in range(cnt - 1):
            dx = x[i, j]
            dy = y[i, j] - tee_y
            in_house = wp.sqrt(dx * dx + dy * dy) < house + R
            if team[i, j] != me and y[i, j] < tee_y and not in_house:
                guard[i, sid[i, j]] = 1
    for j in range(cnt):
        bx[i, j] = x[i, j]
        by[i, j] = y[i, j]
        bvx[i, j] = vx[i, j]
        bvy[i, j] = vy[i, j]
        bw[i, j] = w[i, j]
        ba[i, j] = a[i, j]
        bteam[i, j] = team[i, j]
        bsid[i, j] = sid[i, j]
    k = int(0)
    while True:
        nm = int(0)
        for j in range(cnt):
            if vx[i, j] != zero or vy[i, j] != zero:
                mov[i, nm] = j
                nm = nm + 1
        if nm == 0 or wp.float64(k) * dt > max_t:
            break
        # Sheet._step: the ice
        for q in range(nm):
            j = mov[i, q]
            svx = vx[i, j]
            svy = vy[i, j]
            sw = w[i, j]
            v = wp.sqrt(svx * svx + svy * svy)
            if v > tiny:
                nv = v + (-(a1 / (v + a2) + a3) * g) * kd[i] * dt
                if nv <= zero:
                    vx[i, j] = zero
                    vy[i, j] = zero
                    w[i, j] = zero
                else:
                    ex = svx / v
                    ey = svy / v
                    yaw = zero
                    if wp.abs(sw) > tiny:
                        sg = one
                        if sw < zero:
                            sg = -one
                        yaw = sg * curl * wp.pow(v, curl_exp) * dt
                    lon = nv * wp.cos(yaw)
                    tr = nv * wp.sin(yaw)
                    vx[i, j] = lon * ex - tr * ey
                    vy[i, j] = lon * ey + tr * ex
            if wp.abs(sw) > tiny:
                dw = decay / wp.max(v, v_floor) * dt
                if wp.abs(sw) <= dw:
                    w[i, j] = zero
                else:
                    sg = one
                    if sw < zero:
                        sg = -one
                    w[i, j] = sw - dw * sg
        for q in range(nm):
            j = mov[i, q]
            x[i, j] = x[i, j] + vx[i, j] * dt
            y[i, j] = y[i, j] + vy[i, j] * dt
            a[i, j] = a[i, j] + w[i, j] * dt
        # Sheet._collide
        for pss in range(2):
            hit = int(0)
            for j in range(cnt):
                done[i, j] = 0
            nm0 = nm
            for q in range(nm0):
                ja = mov[i, q]
                done[i, ja] = 1
                for jb in range(cnt):
                    if done[i, jb] != 0:
                        continue
                    dx = x[i, jb] - x[i, ja]
                    dy = y[i, jb] - y[i, ja]
                    if wp.abs(dx) >= wp.float64(2.0) * R or wp.abs(dy) >= wp.float64(2.0) * R:
                        continue
                    d2 = dx * dx + dy * dy
                    if d2 >= wp.float64(4.0) * R * R or d2 == zero:
                        continue
                    d = wp.sqrt(d2)
                    nx = dx / d
                    ny = dy / d
                    tx = -ny
                    ty = nx
                    vax = vx[i, ja] - w[i, ja] * R * ny
                    vay = vy[i, ja] + w[i, ja] * R * nx
                    vbx = vx[i, jb] + w[i, jb] * R * ny
                    vby = vy[i, jb] - w[i, jb] * R * nx
                    rvx = vbx - vax
                    rvy = vby - vay
                    vn = rvx * nx + rvy * ny
                    if vn < zero:
                        jn = -(one + rest) * vn / (wp.float64(2.0) / mass)
                        vt = rvx * tx + rvy * ty
                        jt = -vt / (wp.float64(2.0) / mass + wp.float64(2.0) * R * R / inertia)
                        lim = fric * jn
                        jt = wp.max(-lim, wp.min(lim, jt))
                        jx = jn * nx + jt * tx
                        jy = jn * ny + jt * ty
                        vx[i, ja] = vx[i, ja] - jx / mass
                        vy[i, ja] = vy[i, ja] - jy / mass
                        vx[i, jb] = vx[i, jb] + jx / mass
                        vy[i, jb] = vy[i, jb] + jy / mass
                        tq = (-(R * nx * jy - R * ny * jx)) / inertia
                        w[i, ja] = w[i, ja] + tq
                        w[i, jb] = w[i, jb] + tq
                        ia = sid[i, ja]
                        ib = sid[i, jb]
                        key = wp.min(ia, ib) * cap + wp.max(ia, ib)
                        if touched[i, key] == 0:
                            collisions[i] = collisions[i] + 1
                        touched[i, key] = 1
                        hit = 1
                        got_a = int(0)
                        got_b = int(0)
                        for q2 in range(nm):
                            if mov[i, q2] == ja:
                                got_a = 1
                            if mov[i, q2] == jb:
                                got_b = 1
                        if got_a == 0:
                            mov[i, nm] = ja
                            nm = nm + 1
                        if got_b == 0:
                            mov[i, nm] = jb
                            nm = nm + 1
                    pen = wp.float64(2.0) * R - d
                    if pen > wp.float64(1e-9):
                        c = wp.float64(0.5) * pen
                        x[i, ja] = x[i, ja] - c * nx
                        y[i, ja] = y[i, ja] - c * ny
                        x[i, jb] = x[i, jb] + c * nx
                        y[i, jb] = y[i, jb] + c * ny
            if hit == 0:
                break
        # the side and back lines
        m2 = int(0)
        for j in range(cnt):
            side = wp.abs(x[i, j]) + R >= half_w
            if side or y[i, j] - R > back_y:
                if side:
                    removed[i, sid[i, j]] = 1
                else:
                    removed[i, sid[i, j]] = 2
            else:
                if m2 != j:
                    x[i, m2] = x[i, j]
                    y[i, m2] = y[i, j]
                    vx[i, m2] = vx[i, j]
                    vy[i, m2] = vy[i, j]
                    w[i, m2] = w[i, j]
                    a[i, m2] = a[i, j]
                    team[i, m2] = team[i, j]
                    sid[i, m2] = sid[i, j]
                m2 = m2 + 1
        cnt = m2
        k = k + 1
    steps[i] = k
    # throw_from: a delivered stone at rest short of the far hog line is removed, unless it struck a stone
    hit_any = int(0)
    for o in range(cap):
        if o != nid and touched[i, wp.min(nid, o) * cap + wp.max(nid, o)] != 0:
            hit_any = 1
    struck[i] = hit_any
    if hit_any == 0:
        m2 = int(0)
        for j in range(cnt):
            if sid[i, j] == nid and y[i, j] < hog_y + R:
                removed[i, nid] = 3
            else:
                if m2 != j:
                    x[i, m2] = x[i, j]
                    y[i, m2] = y[i, j]
                    vx[i, m2] = vx[i, j]
                    vy[i, m2] = vy[i, j]
                    w[i, m2] = w[i, j]
                    a[i, m2] = a[i, j]
                    team[i, m2] = team[i, j]
                    sid[i, m2] = sid[i, j]
                m2 = m2 + 1
        cnt = m2
    # throw_rules: an opposition guard moved out of play -> everything back, the delivered stone removed
    lost = int(0)
    for o in range(cap):
        if guard[i, o] != 0:
            here = int(0)
            for j in range(cnt):
                if sid[i, j] == o:
                    here = 1
            if here == 0:
                lost = 1
    fgz_violation[i] = lost
    if lost != 0:
        cnt = n[i] - 1
        for j in range(cnt):
            x[i, j] = bx[i, j]
            y[i, j] = by[i, j]
            vx[i, j] = bvx[i, j]
            vy[i, j] = bvy[i, j]
            w[i, j] = bw[i, j]
            a[i, j] = ba[i, j]
            team[i, j] = bteam[i, j]
            sid[i, j] = bsid[i, j]
        for o in range(cap):
            removed[i, o] = 0
        removed[i, nid] = 4
    n[i] = cnt


def default_device() -> str:
    """The device when none is named: the GPU if the machine has one, else the CPU (Warp's CPU device, much slower)."""
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _wp_device(dev: torch.device) -> str:
    return "cpu" if dev.type == "cpu" else f"cuda:{dev.index or 0}"


class Sheet:
    """The stones on the sheet of num_envs worlds, at most CAP each, in curling.py's frame (the hack the origin, +y down
    the sheet to the house, +x right). Tensors (num_envs, CAP) in list order, the first n of each world alive: x, y, vx,
    vy, w (rad/s, ccw +), a (the stone's turn, rad), team (0 your team, 1 the other), sid (the stone's id 0..CAP-1);
    n (num_envs,); kd (num_envs,) the ice's deceleration scale (1.0 = FCV1's ice; the match draws it per match from
    curling.KD_RANGE and does not tell it).
    place(ids, x, y, team, alive=None, sid=None) puts stones at rest (k, S) on worlds ids (alive: which of the S
    columns are stones); clear(ids). throw(go, team, state, ...) runs a stone from its release state on the worlds of
    the mask go: ev after it holds collisions, removed (num_envs, CAP) by stone id (REMOVED codes; this throw's),
    struck (the stone touched another), fgz_violation, t (s to rest), thrown (go). score() is curling.score_end."""

    def __init__(self, num_envs: int, device=None, stream=None):
        self.N = N = int(num_envs)
        self.dev = dev = torch.device(device or default_device())
        self.stream = stream
        f64, i32 = torch.float64, torch.int32
        z = lambda dt=f64: torch.zeros(N, CAP, dtype=dt, device=dev)  # noqa: E731
        self.x, self.y, self.vx, self.vy, self.w, self.a = (z() for _ in range(6))
        self.team, self.sid = z(i32), z(i32)
        self.n = torch.zeros(N, dtype=i32, device=dev)
        self.kd = torch.ones(N, dtype=f64, device=dev)
        self._b = [z() for _ in range(6)] + [z(i32), z(i32)]
        self._mov = torch.zeros(N, 2 * CAP, dtype=i32, device=dev)
        self._done, self._guard = z(i32), z(i32)
        self._touched = torch.zeros(N, CAP * CAP, dtype=i32, device=dev)
        self._go = torch.zeros(N, dtype=i32, device=dev)
        self._new = torch.zeros(N, dtype=i32, device=dev)
        self._fgz = torch.zeros(N, dtype=i32, device=dev)
        self.ev = {"collisions": torch.zeros(N, dtype=i32, device=dev), "removed": z(i32),
                   "struck": torch.zeros(N, dtype=i32, device=dev), "fgz_violation": torch.zeros(N, dtype=i32, device=dev),
                   "steps": torch.zeros(N, dtype=i32, device=dev), "thrown": torch.zeros(N, dtype=torch.bool, device=dev)}
        self.P = torch.tensor([C.DT, C.R, C.MASS, C.INERTIA, C.RESTITUTION, C.FRICTION, C.HALF_W, C.BACK_Y,
                               FCV1["a1"], FCV1["a2"], FCV1["a3"], C.G, FCV1["curl"], FCV1["curl_exp"],
                               FCV1["spin_decay"], FCV1["v_floor"], C.HOG_Y, C.TEE_Y, C.HOUSE_R], dtype=f64, device=dev)

    def _ids(self, ids):
        return torch.arange(self.N, device=self.dev) if ids is None else \
            torch.as_tensor(ids, device=self.dev).long().reshape(-1)

    def clear(self, ids=None) -> None:
        ids = self._ids(ids)
        self.n[ids] = 0
        for t in (self.x, self.y, self.vx, self.vy, self.w, self.a):
            t[ids] = 0.0
        self.team[ids] = 0
        self.sid[ids] = 0

    def place(self, ids, x, y, team, alive=None, sid=None) -> None:
        """Stones at rest on worlds ids (default all; anything already there is cleared): x, y, team (k, S) or (S,);
        alive (k, S) bool: the columns that are stones (default all); sid: their ids (default: team t's stones
        t * N_STONES + 0, 1, ... in column order). Positions are not checked (LayoutSampler draws legal ones)."""
        ids = self._ids(ids)
        k = len(ids)
        f = lambda v, dt: torch.as_tensor(v, device=self.dev).to(dt).expand(k, -1) if torch.as_tensor(v).dim() \
            else torch.as_tensor(v, device=self.dev).to(dt).expand(k, 1)  # noqa: E731
        X, Y = f(x, torch.float64), f(y, torch.float64)
        TM = f(team, torch.int32).expand_as(X)
        S = X.shape[1]
        if S > CAP:
            raise ValueError(f"at most {CAP} stones on a sheet")
        A = torch.ones(k, S, dtype=torch.bool, device=self.dev) if alive is None else \
            torch.as_tensor(alive, device=self.dev).bool().expand(k, S)
        if sid is None:
            rank = torch.cumsum(A & (TM == 0), 1) - 1
            rank = torch.where(TM == 0, rank, torch.cumsum(A & (TM == 1), 1) - 1)
            SI = (TM * C.N_STONES + rank).to(torch.int32)
        else:
            SI = torch.as_tensor(sid, device=self.dev).to(torch.int32).expand(k, S)
        if bool(((SI < 0) | (SI >= CAP))[A].any()):
            raise ValueError(f"stone ids are 0..{CAP - 1} ({C.N_STONES} per team)")
        order = torch.argsort((~A).to(torch.int8), dim=1, stable=True)           # the alive columns first, in order
        g = lambda t: torch.gather(t, 1, order)  # noqa: E731
        self.clear(ids)
        cnt = A.sum(1).to(torch.int32)
        live = torch.arange(S, device=self.dev)[None, :] < cnt[:, None]
        for dst, src in ((self.x, X), (self.y, Y)):
            dst[ids, :S] = torch.where(live, g(src), 0.0)
        self.team[ids, :S] = torch.where(live, g(TM), 0)
        self.sid[ids, :S] = torch.where(live, g(SI), 0)
        self.n[ids] = cnt

    def free_id(self, team) -> torch.Tensor:
        """Per world, the first id of team's block (team * N_STONES ...) not on the sheet, else the first free id."""
        present = torch.zeros(self.N, CAP + 1, dtype=torch.bool, device=self.dev)
        live = torch.arange(CAP, device=self.dev)[None, :] < self.n[:, None]
        present.scatter_(1, torch.where(live, self.sid.long(), CAP), True)
        present = present[:, :CAP]
        tm = torch.as_tensor(team, device=self.dev).long().expand(self.N)
        pref = (torch.arange(CAP, device=self.dev)[None, :] // C.N_STONES) == tm[:, None]
        score = (~present).long() * 2 + pref.long()
        return torch.argmax(score * 100 - torch.arange(CAP, device=self.dev)[None, :], 1).to(torch.int32)

    def throw(self, go, team, x, y, vx, vy, w, sid=None, fgz=False, max_t: float = 120.0) -> dict:
        """curling.Sheet.throw_rules on the worlds of the bool mask go (num_envs,): a stone of team from its release
        state (x, y, vx, vy, w: (num_envs,) each, tensors or numbers) runs with everything else to rest; fgz (bool or
        per world): the five-rock rule (WCF R6(b): the first five stones of an end); sid: the stone's id (default
        free_id(team)). Returns ev."""
        dev, N = self.dev, self.N
        go = torch.as_tensor(go, device=dev).bool().expand(N)
        go = go & (self.n < CAP)
        f64 = lambda v: torch.as_tensor(v, dtype=torch.float64, device=dev).expand(N)  # noqa: E731
        tm = torch.as_tensor(team, device=dev).to(torch.int32).expand(N)
        sd = self.free_id(tm) if sid is None else torch.as_tensor(sid, device=dev).to(torch.int32).expand(N)
        j = self.n.long().clamp(max=CAP - 1)[:, None]
        for dst, src in ((self.x, x), (self.y, y), (self.vx, vx), (self.vy, vy), (self.w, w)):
            dst.scatter_(1, j, torch.where(go, f64(src), dst.gather(1, j)[:, 0])[:, None])
        self.a.scatter_(1, j, torch.where(go, torch.zeros_like(f64(0.0)), self.a.gather(1, j)[:, 0])[:, None])
        self.team.scatter_(1, j, torch.where(go, tm, self.team.gather(1, j)[:, 0])[:, None])
        self.sid.scatter_(1, j, torch.where(go, sd, self.sid.gather(1, j)[:, 0])[:, None])
        self.n += go.to(torch.int32)
        self._go.copy_(go.to(torch.int32))
        self._new.copy_(sd)
        self._fgz.copy_(torch.as_tensor(fgz, device=dev).to(torch.int32).expand(N))
        for key in ("collisions", "struck", "fgz_violation", "steps"):
            self.ev[key].masked_fill_(go, 0)
        self.ev["removed"].masked_fill_(go[:, None], 0)
        self._touched.masked_fill_(go[:, None], 0)
        W = wp.from_torch
        with _stream(dev, self.stream):
            wp.launch(_sheet_kernel, dim=N, device=_wp_device(dev),
                      inputs=[W(self._go), W(self.n), W(self._new), W(self._fgz), W(self.kd), float(max_t), W(self.P),
                              W(self.x), W(self.y), W(self.vx), W(self.vy), W(self.w), W(self.a), W(self.team),
                              W(self.sid), *[W(b) for b in self._b], W(self._mov), W(self._done), W(self._touched),
                              W(self._guard), W(self.ev["collisions"]), W(self.ev["removed"]), W(self.ev["struck"]),
                              W(self.ev["fgz_violation"]), W(self.ev["steps"])])
        self.ev["thrown"] = go.clone()
        self.ev["t"] = self.ev["steps"].to(torch.float64) * C.DT
        return self.ev

    def score(self) -> tuple[torch.Tensor, torch.Tensor]:
        """curling.score_end per world: (team, points); team -1 and 0 points for a blank end."""
        live = torch.arange(CAP, device=self.dev)[None, :] < self.n[:, None]
        d = torch.sqrt(self.x ** 2 + (self.y - C.TEE_Y) ** 2)
        inh = live & (d < C.HOUSE_R + C.R)
        big = torch.full_like(d, 1e9)
        d0 = torch.where(inh & (self.team == 0), d, big).min(1).values
        d1 = torch.where(inh & (self.team == 1), d, big).min(1).values
        any_in = inh.any(1)
        win = torch.where(d0 < d1, 0, 1)
        lim = torch.where(win == 0, d1, d0)
        pts = (inh & (self.team == win[:, None]) & (d < lim[:, None])).sum(1)
        return torch.where(any_in, win, -1), torch.where(any_in, pts, 0)

    def stones(self) -> dict:
        """The stones as tensors (num_envs, CAP) with alive (the first n of each world)."""
        live = torch.arange(CAP, device=self.dev)[None, :] < self.n[:, None]
        return {"x": self.x, "y": self.y, "vx": self.vx, "vy": self.vy, "w": self.w, "team": self.team,
                "sid": self.sid, "alive": live, "n": self.n}


class _stream:
    """Warp's launch ordered with torch (as shuttle_gpu): on a given Warp stream, or after torch's current stream."""

    def __init__(self, dev: torch.device, stream=None):
        self.dev, self.stream, self.s = dev, stream, None

    def __enter__(self):
        if self.dev.type == "cpu":
            return self
        if self.stream is not None:
            self.s = wp.ScopedStream(self.stream)
            self.s.__enter__()
        else:
            torch.cuda.current_stream(self.dev).synchronize()
        return self

    def __exit__(self, *a):
        if self.s is not None:
            self.s.__exit__(*a)
        elif self.dev.type != "cpu":
            wp.synchronize_device(_wp_device(self.dev))
        return False


# ---------------------------------------------------------------------------------------------- the delivery
@wp.kernel
def _contacts_kernel(nacon: wp.array(dtype=wp.int32), worldid: wp.array(dtype=wp.int32),
                     geom: wp.array(dtype=wp.vec2i), pos: wp.array(dtype=wp.vec3),
                     efc_address: wp.array2d(dtype=wp.int32), efc_force: wp.array2d(dtype=wp.float32),
                     cvel: wp.array2d(dtype=wp.spatial_vector), subtree_com: wp.array2d(dtype=wp.vec3),
                     xipos: wp.array2d(dtype=wp.vec3), mu: wp.array(dtype=wp.float32),
                     gbody: wp.array(dtype=wp.int32), groot: wp.array(dtype=wp.int32),
                     flags: wp.array(dtype=wp.int32), ice: int, v_eps: wp.float32,
                     fr: wp.array3d(dtype=wp.float32), touch: wp.array(dtype=wp.int32),
                     bad_ice: wp.array(dtype=wp.int32)):
    """Per contact of the last step: the ice's Coulomb friction on a slider (delivery.IceFriction, summed per body into
    fr (nworld, nbody, 6)), a robot-stone (or hand-probe) contact (touch) and a robot geom other than the sliders on
    the ice (bad_ice). flags: 1 robot, 2 stone, 4 robot but not a slider, 8 the hand's link, 16 the probe."""
    c = wp.tid()
    if c >= nacon[0]:
        return
    wid = worldid[c]
    g0 = geom[c][0]
    g1 = geom[c][1]
    f0 = flags[g0]
    f1 = flags[g1]
    if ((f0 & 1) != 0 and (f1 & 2) != 0) or ((f1 & 1) != 0 and (f0 & 2) != 0) or \
            ((f0 & 8) != 0 and (f1 & 16) != 0) or ((f1 & 8) != 0 and (f0 & 16) != 0):
        touch[wid] = 1
    if (g0 == ice and (f1 & 4) != 0) or (g1 == ice and (f0 & 4) != 0):
        bad_ice[wid] = 1
    if g0 != ice and g1 != ice:
        return
    other = g0
    if g0 == ice:
        other = g1
    adr = efc_address[c, 0]
    if mu[other] <= wp.float32(0.0) or adr < 0:
        return
    b = gbody[other]
    p = pos[c]
    N = wp.max(efc_force[wid, adr], wp.float32(0.0))
    cv = cvel[wid, b]
    r = p - subtree_com[wid, groot[other]]
    vx = cv[3] + cv[1] * r[2] - cv[2] * r[1]
    vy = cv[4] + cv[2] * r[0] - cv[0] * r[2]
    k = -mu[other] * N / wp.max(wp.sqrt(vx * vx + vy * vy), v_eps)
    Fx = k * vx
    Fy = k * vy
    q = p - xipos[wid, b]
    wp.atomic_add(fr, wid, b, 0, Fx)
    wp.atomic_add(fr, wid, b, 1, Fy)
    wp.atomic_add(fr, wid, b, 3, -q[2] * Fy)
    wp.atomic_add(fr, wid, b, 4, q[2] * Fx)
    wp.atomic_add(fr, wid, b, 5, q[0] * Fy - q[1] * Fx)


def push_rows(push_off: float, a: float = float(K["push_accel_max_m_s2"])) -> list:
    """The push to push_off (m/s) at the constant acceleration a, the last row less (slide.py push_rows)."""
    n = max(1, math.ceil(round(push_off / (a * DT * ROW_STEPS), 9)))
    if n > int(K["push_rows_max"]):
        raise ValueError(f"push_off {push_off} m/s needs {n} rows at {a} m/s^2 (at most {K['push_rows_max']})")
    return [a] * (n - 1) + [round(push_off / (DT * ROW_STEPS) - a * (n - 1), 6)]


def plan_steps(prev, row):
    """One 20 ms plan row as the match passes it to the robot (delivery.Drive.row): two 10 ms control steps, the
    targets half way from the previous row, then the row, both with the rows' slope as the velocity target. prev, row:
    (..., 17) tensors. Returns ((half, row), qd)."""
    return ((prev + row) / 2.0, row), (row - prev) / (DT * ROW_STEPS)


def execution_scatter(n: int, gen: torch.Generator | None = None, device="cpu"):
    """The match's execution scatter of n deliver commands (curling.Match._noise: curling.PLAYER_NOISE, 1 sigma): dv
    (m/s, on the push's speed: delivery.Delivery.deliver scales your accel rows by max(v + dv, 0) / v) and da (deg,
    on the delivery angle). The release time and the plan are not scattered."""
    z = torch.randn(n, 2, generator=gen, device=device, dtype=torch.float64)
    return z[:, 0] * C.PLAYER_NOISE["speed"], z[:, 1] * C.PLAYER_NOISE["angle_deg"]


def scatter_push(accel: torch.Tensor, dv: torch.Tensor) -> torch.Tensor:
    """Push rows (k, rows) scaled as the match scales them for an execution scatter dv (k,)."""
    v = accel.sum(1, keepdim=True) * DT * ROW_STEPS
    f = torch.where(v > 0, torch.clamp(v + dv[:, None], min=0.0) / torch.where(v > 0, v, 1.0), 1.0)
    return accel * f


def _rotq(qz, q):
    """Quaternion product qz * q (wxyz) on tensors."""
    w1, x1, y1, z1 = qz.unbind(-1)
    w2, x2, y2, z2 = q.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


class CurlingTwin(T.GpuTwin):
    """GpuTwin on the delivery's world with the stone, the ice, the push, the release, the faults and the sheet (module
    docstring). Extra arguments: sheet (run a delivery's stone on its world's sheet when the delivery ends without a
    fault; default True); seed (the twin's generator: sensing, the curl of stones released without spin).

    reset(env_ids, accel, angle, release_s, start_x, k0, fgz): one delivery per world (accel: push rows (rows,) or (k,
    rows) m/s^2, one per 20 ms; angle deg; release_s s or inf (then release(ids) lets go); k0: the plan's first 20 ms
    row (None: no plan, the pose held); fgz: the five-rock rule for this stone on the sheet). step(rows, qd, tau, kp, kd):
    one 10 ms control step (rows of the 17 upper-body joints, or of all 29); the robot and the stone in every world.
    ev after each step (num_envs,): ks (physics steps since the start), released, released_now, t_release, x, y, vx,
    vy, omega, speed, direction_deg (the stone at the release), spin (+1 ccw, -1 cw, 0), w (rad/s: the spin rule's,
    0 without spin), fault (FAULTS code), fell, fell_t, touched, touched_t, done (the delivery is over: after_s after the
    release, or a fault before it), done_now. sheet.ev / sheet.score() after a delivery that went onto the sheet."""

    def __init__(self, model=MODEL, chain=CHAIN, num_envs: int = 1024, device: str | None = None, sheet: bool = True,
                 seed: int = 0, **kw):
        self._ready = False
        m = T.load_model(model)
        super().__init__(m, chain, num_envs=num_envs, device=device or default_device(), seed=seed, **kw)
        m, dev, N = self.m, self.dev, self.n_envs
        L, f32 = torch.long, torch.float32
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
        self.pelvis, self.torso, self.stone_b = bid("pelvis"), bid("torso_link"), bid("stone")
        self.ice = gid("ice")
        self.eq = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "hold")
        sj = int(m.body_jntadr[self.stone_b])
        self.sq = int(m.jnt_qposadr[sj]) + torch.arange(7, device=dev)
        self.sv = int(m.jnt_dofadr[sj]) + torch.arange(6, device=dev)
        self.probe = int(m.body_mocapid[bid(PROBE)])
        robot = np.array([m.body_rootid[m.geom_bodyid[g]] == self.pelvis and
                          bool(m.geom_contype[g] or m.geom_conaffinity[g]) for g in range(m.ngeom)])
        sole = np.zeros(m.ngeom, bool)
        for s in ("left", "right"):
            sole |= (m.geom_bodyid == bid(f"{s}_ankle_roll_link")) & (m.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        sole[gid("palm_pad")] = True
        stone = np.array([m.body_rootid[m.geom_bodyid[g]] == self.stone_b for g in range(m.ngeom)])
        hand = np.array([m.geom_bodyid[g] == bid(K["contacts"]["hand_link"]) and robot[g] for g in range(m.ngeom)])
        probe = np.array([m.geom_bodyid[g] == bid(PROBE) for g in range(m.ngeom)])
        flags = robot * 1 + stone * 2 + (robot & ~sole) * 4 + hand * 8 + probe * 16
        sliders = np.array([m.geom_condim[g] == 1 and g != self.ice for g in range(m.ngeom)])
        mu = np.where(sliders, m.geom_friction[:, 0], 0.0)
        wd = lambda a, dt: wp.array(np.asarray(a), dtype=dt, device=self.wp_device)  # noqa: E731
        self._mu, self._flags = wd(mu, wp.float32), wd(flags.astype(np.int32), wp.int32)
        self._gbody = wd(m.geom_bodyid.astype(np.int32), wp.int32)
        self._groot = wd(m.body_rootid[m.geom_bodyid].astype(np.int32), wp.int32)
        self.v_eps = float(K["ice"]["v_eps_m_s"])
        with wp.ScopedDevice(self.wp_device):
            self._fr = wp.zeros((N, m.nbody, 6), dtype=wp.float32)
            self._touch = wp.zeros(N, dtype=wp.int32)
            self._bad = wp.zeros(N, dtype=wp.int32)
        t = wp.to_torch
        self.fr, self.touch_now, self.bad_now = t(self._fr), t(self._touch), t(self._bad)
        d = self.wd
        self.xfrc = t(d.xfrc_applied).view(N, m.nbody, 6)
        self.mocap_pos, self.mocap_quat = t(d.mocap_pos), t(d.mocap_quat)
        self.eq_active = t(d.eq_active)
        self.xmat = t(d.xmat).view(N, m.nbody, 3, 3)
        push = [b for b in range(m.nbody) if m.body_rootid[b] in (self.pelvis, self.stone_b)]
        self.push_b = torch.as_tensor(push, device=dev, dtype=L)
        self.push_m = torch.as_tensor(m.body_mass[push], dtype=f32, device=dev)
        key = m.key("start")
        self.q_start = torch.as_tensor(key.qpos, dtype=self.qpos.dtype, device=dev)
        self.fq = self.rq7
        names = list(self.c.joints)
        self.pose_row = torch.as_tensor([K["pose_targets"][K["row_joints"].index(n)] if n in K["row_joints"] else 0.0
                                         for n in names], dtype=f32, device=dev)
        self.hold_kp = torch.as_tensor(np.asarray(self.c.hold_kp, float), dtype=f32, device=dev)
        self.hold_kd = torch.as_tensor(np.asarray(self.c.hold_kd, float), dtype=f32, device=dev)
        self.after = int(round(float(K["after_s"]) / DT))
        self.check = int(K["check_steps"])
        self.stopped = float(K["stopped_m_s"])
        self.t_max = float(K["t_max_s"])
        self.v_max = float(K["release_speed_max_m_s"])
        self.spin_omega = float(K["spin_omega_rad_s"])
        self.drop_m, self.tilt = float(K["drop_m"]), float(K["tilt_deg"])
        self.auto_sheet = bool(sheet)
        self.sheet = Sheet(N, dev, stream=self._stream)
        self.gen.manual_seed(int(seed))
        R = int(K["push_rows_max"])
        zf = lambda: torch.zeros(N, device=dev)  # noqa: E731
        zl = lambda: torch.zeros(N, dtype=L, device=dev)  # noqa: E731
        zb = lambda: torch.zeros(N, dtype=torch.bool, device=dev)  # noqa: E731
        self.accel = torch.zeros(N, R + 1, device=dev)
        self.dir = torch.zeros(N, 3, device=dev)
        self.k_push, self.k_rel, self.k_plan, self.k_end = zl(), zl(), zl(), zl()
        self.ks = zl()
        self.z0, self.roll0, self.pitch0 = zf(), zf(), zf()
        self.q_frame = torch.zeros(N, 4, device=dev)
        self.fgz = zb()
        self.grav = torch.zeros(N, self.c.n, dtype=torch.bool, device=dev)
        self.any_grav = True
        self.ev = {"ks": self.ks, "released": zb(), "released_now": zb(), "t_release": zf(), "x": zf(), "y": zf(),
                   "vx": zf(), "vy": zf(), "omega": zf(), "speed": zf(), "direction_deg": zf(), "w": zf(),
                   "spin": torch.zeros(N, dtype=torch.int32, device=dev), "fault": torch.zeros(N, dtype=torch.int32,
                                                                                               device=dev),
                   "fell": zb(), "fell_t": zf(), "touched": zb(), "touched_t": zf(), "done": zb(), "done_now": zb(),
                   "fast": zb()}
        self._ready = True
        self.reset()

    # ------------------------------------------------------------------ a delivery
    def reset(self, env_ids=None, accel=None, angle=0.0, release_s=math.inf, start_x=0.0, k0=0, fgz=False,
              **kw) -> dict:
        """One delivery in worlds env_ids (default all; module docstring). The robot's joints, its pelvis and the stone
        start at the keyframe's settled state turned by the angle and moved start_x along the hack, at rest; the hold
        on; the legs locked, the waist and arms holding the pose's targets until the plan's row k0."""
        st = super().reset(env_ids=env_ids, **kw)
        if not self._ready:
            return st
        dev, N = self.dev, self.n_envs
        ids = torch.arange(N, device=dev) if env_ids is None else torch.as_tensor(env_ids, device=dev).long().reshape(-1)
        k = len(ids)
        f = lambda v: torch.as_tensor(v, dtype=torch.float64, device=dev).expand(k)  # noqa: E731
        ang, sx, rel = f(angle), f(start_x), f(release_s)
        if bool(((ang.abs() > float(K["angle_limit_deg"])) | (sx.abs() > float(K["start_x_max_m"])) |
                 (rel < 0) | torch.isnan(rel)).any()):
            raise ValueError("angle, start_x or release_s out of the delivery's ranges (slide.json)")
        with self._in():
            qp = self.q_start.expand(k, -1).clone()
            th = -torch.deg2rad(ang)
            c, s = torch.cos(th), torch.sin(th)
            qz = torch.stack([torch.cos(th / 2), 0 * th, 0 * th, torch.sin(th / 2)], -1)
            for a in (int(self.rq7[0]), int(self.sq[0])):
                px, py = qp[:, a].clone(), qp[:, a + 1].clone()
                qp[:, a] = c * px - s * py + sx
                qp[:, a + 1] = s * px + c * py
                qp[:, a + 3:a + 7] = _rotq(qz.to(qp.dtype), qp[:, a + 3:a + 7])
            self.qpos[ids] = qp
            self.qvel[ids] = 0.0
            self.qacc_warmstart[ids] = 0.0
            self.held_pose[ids] = qp[:, self.rq7]
            self.eq_active[ids, self.eq] = True
            self.mocap_pos[ids, self.probe] = torch.tensor(PROBE_PARK, dtype=self.mocap_pos.dtype, device=dev)
            self.mocap_quat[ids, self.probe] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=self.mocap_quat.dtype,
                                                            device=dev)
            self.q_frame[ids] = torch.stack([qz[:, 0], 0 * th, 0 * th, -qz[:, 3]], -1).float()
            self.row[ids] = torch.where(self.agent, self.pose_row, self.row[ids])
            self.kp_row[ids] = torch.where(self.agent, self.hold_kp, self.kp0)
            self.kd_row[ids] = torch.where(self.agent, self.hold_kd, self.kd0)
            A = torch.zeros(k, self.accel.shape[1], device=dev)
            npush = torch.zeros(k, dtype=torch.long, device=dev)
            if accel is not None:
                a_ = torch.as_tensor(accel, dtype=torch.float32, device=dev)
                a_ = a_.expand(k, -1) if a_.dim() == 1 else a_
                if a_.shape[1] > int(K["push_rows_max"]):
                    raise ValueError(f"at most {K['push_rows_max']} push rows")
                A[:, :a_.shape[1]] = a_
                npush[:] = a_.shape[1]
            self.accel[ids] = A
            rad = torch.deg2rad(ang).float()
            self.dir[ids] = torch.stack([torch.sin(rad), torch.cos(rad), 0 * rad], -1)
            self.k_push[ids] = npush * ROW_STEPS
            kr = torch.where(torch.isfinite(rel), torch.ceil(torch.round(rel / DT, decimals=6)),
                             torch.full_like(rel, float(NEVER)))
            self.k_rel[ids] = kr.long()
            kk = torch.as_tensor(NEVER if k0 is None else k0, device=dev).long().expand(k)
            self.k_plan[ids] = torch.where(kk >= NEVER, NEVER, kk * ROW_STEPS)
            self.k_end[ids] = NEVER
            self.ks[ids] = 0
            self.fgz[ids] = torch.as_tensor(fgz, device=dev).bool().expand(k)
            for key, v in self.ev.items():
                if key != "ks":
                    v[ids] = 0
            self.xfrc[ids] = 0.0
            with wp.ScopedDevice(self.wp_device):
                mjw.forward(self.wm, self.wd)
            self.z0[ids] = self.xpos[ids, self.pelvis, 2].float()
            Rt = self.xmat[ids, self.torso].float()
            self.roll0[ids] = torch.asin(Rt[:, 2, 1])
            self.pitch0[ids] = torch.asin(-Rt[:, 2, 0])
            keep = self.fr.clone()
            self._contacts()
            mask = torch.zeros(N, dtype=torch.bool, device=dev)
            mask[ids] = True
            self.fr.copy_(torch.where(mask[:, None, None], self.fr, keep))
            st = self.state()
        self._out()
        return st

    def release(self, env_ids) -> None:
        """Let go in worlds env_ids at the next physics step (as a release_s there)."""
        ids = torch.as_tensor(env_ids, device=self.dev).long().reshape(-1)
        with self._in():
            self.k_rel[ids] = torch.minimum(self.k_rel[ids], self.ks[ids])
        self._out()

    def limit(self, rows, qd=None, tau=None, kp=None, kd=None):
        """The chain's row limiter, then the match's delivery: worlds before their plan's row k0 hold the pose's
        targets with the hold gains and gravity compensation (delivery.Drive.lock); a plan without gains gets the
        platform's."""
        super().limit(rows, qd, tau, kp, kd)
        if not self._ready:
            return
        ag = self.agent
        if kp is None:
            self.kp_row = torch.where(ag, self.kp0, self.kp_row)
        if kd is None:
            self.kd_row = torch.where(ag, self.kd0, self.kd_row)
        hold = (self.ks < self.k_plan)[:, None] & ag
        self.row = torch.where(hold, self.pose_row, self.row)
        self.qd_row = torch.where(hold, 0.0, self.qd_row)
        self.ff_row = torch.where(hold, 0.0, self.ff_row)
        self.kp_row = torch.where(hold, self.hold_kp, self.kp_row)
        self.kd_row = torch.where(hold, self.hold_kd, self.kd_row)
        self.saturated = self.saturated & ~hold.any(-1)
        self.grav = hold

    def _contacts(self):
        """The contact kernel on the current contacts: fr (the ice's friction for the next step), touch_now, bad_now."""
        d = self.wd
        self.fr.zero_()
        self.touch_now.zero_()
        self.bad_now.zero_()
        with wp.ScopedDevice(self.wp_device):
            wp.launch(_contacts_kernel, dim=d.naconmax,
                      inputs=[d.nacon, d.contact.worldid, d.contact.geom, d.contact.pos, d.contact.efc_address,
                              d.efc.force, d.cvel, d.subtree_com, d.xipos, self._mu, self._gbody, self._groot,
                              self._flags, int(self.ice), float(self.v_eps)],
                      outputs=[self._fr, self._touch, self._bad])

    def _phys(self):
        if not self._ready:
            return super()._phys()
        ev, ks = self.ev, self.ks
        live = ~ev["done"]
        held = live & ~ev["released"]
        sq, sv = self.sq, self.sv
        # the release (the first step at or after release_s): the hold opens, the stone's state
        rel = held & (ks >= self.k_rel)
        stv = self.qvel[:, sv].float()
        R = self.xmat[:, self.stone_b].float()
        om = (R @ stv[:, 3:, None])[:, 2, 0]
        pos = self.qpos[:, sq[:2]].float()
        t = ks.float() * DT
        for key, v in (("x", pos[:, 0]), ("y", pos[:, 1]), ("vx", stv[:, 0]), ("vy", stv[:, 1]), ("omega", om),
                       ("t_release", t)):
            ev[key] = torch.where(rel, v, ev[key])
        sp = torch.sqrt(ev["vx"] ** 2 + ev["vy"] ** 2)
        ev["speed"] = torch.where(rel, sp, ev["speed"])
        ev["direction_deg"] = torch.where(rel, torch.rad2deg(torch.atan2(ev["vx"], ev["vy"])), ev["direction_deg"])
        spun = om.abs() >= self.spin_omega
        sg = torch.where(spun, torch.sign(om), 0.0).to(torch.int32)
        ev["spin"] = torch.where(rel, sg, ev["spin"])
        ev["fast"] = torch.where(rel, sp > self.v_max, ev["fast"])
        self.eq_active[:, self.eq] = self.eq_active[:, self.eq] & ~rel
        ev["released"] = ev["released"] | rel
        ev["released_now"] = ev["released_now"] | rel
        self.k_end = torch.where(rel, ks + self.after, self.k_end)
        end0 = rel & (self.k_end <= ks)                                   # after_s = 0
        # still held: the near hog line, a stone stopped (delivery._run)
        ys, vys = self.qpos[:, sq[1]].float(), self.qvel[:, sv[1]].float()
        hog = held & ~rel & (ys >= HOG_NEAR - STONE_R)
        stop = held & ~rel & ~hog & (ks >= self.k_push) & ((vys < self.stopped) | (t >= self.t_max))
        ev["fault"] = torch.where(hog, HOG, torch.where(stop, NO_RELEASE, ev["fault"]))
        self._finish(hog | stop | end0)
        # the forces: the ice (from the last step's contacts), the push
        xf = self.xfrc
        xf.copy_(self.fr)
        push = live & ~hog & ~stop & (ks <= self.k_push)
        a = torch.gather(self.accel, 1, torch.clamp(ks // ROW_STEPS, max=self.accel.shape[1] - 1)[:, None])[:, 0]
        a = torch.where(push & (ks < self.k_push), a, 0.0)
        xf[:, self.push_b, :3] += self.push_m[None, :, None] * (self.dir * a[:, None])[:, None, :]
        # the probe on a released stone
        on = ev["released"]
        self.mocap_pos[:, self.probe] = torch.where(on[:, None], self.qpos[:, sq[:3]].to(self.mocap_pos.dtype),
                                                    torch.tensor(PROBE_PARK, dtype=self.mocap_pos.dtype,
                                                                 device=self.dev))
        self.mocap_quat[:, self.probe] = torch.where(on[:, None], self.qpos[:, sq[3:]].to(self.mocap_quat.dtype),
                                                     torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=self.mocap_quat.dtype,
                                                                  device=self.dev))
        super()._phys()
        self.ks += 1
        ks = self.ks
        self._contacts()
        live = ~ev["done"]
        t = ks.float() * DT
        touch = live & ev["released"] & ~ev["touched"] & (self.touch_now > 0)
        ev["touched"] = ev["touched"] | touch
        ev["touched_t"] = torch.where(touch, t, ev["touched_t"])
        chk = live & ~ev["fell"] & (ks % self.check == 0)
        drop = self.z0 - self.xpos[:, self.pelvis, 2].float()
        Rt = self.xmat[:, self.torso].float()
        tilt = torch.maximum((torch.rad2deg(torch.asin(Rt[:, 2, 1].clamp(-1, 1)) - self.roll0)).abs(),
                             (torch.rad2deg(torch.asin((-Rt[:, 2, 0]).clamp(-1, 1)) - self.pitch0)).abs())
        fell = chk & ((drop > self.drop_m) | (tilt > self.tilt) | (self.bad_now > 0))
        ev["fell"] = ev["fell"] | fell
        ev["fell_t"] = torch.where(fell, t, ev["fell_t"])
        fall = fell & ~ev["released"]
        ev["fault"] = torch.where(fall, FALL, ev["fault"])
        self._finish(fall | (live & ev["released"] & (ks >= self.k_end)))

    def _finish(self, now):
        """Deliveries over now: the touch and speed faults of a released stone, done."""
        ev = self.ev
        r = now & ev["released"] & (ev["fault"] == NONE)
        ev["fault"] = torch.where(r & ev["touched"], TOUCH, torch.where(r & ev["fast"], FAST, ev["fault"]))
        sp = torch.where(ev["spin"] != 0, ev["spin"].float(),
                         torch.where(torch.rand(self.n_envs, generator=self.gen, device=self.dev) < 0.5, 1.0, -1.0))
        ev["w"] = torch.where(r, torch.where(ev["spin"] != 0, ev["spin"].float() * C.SPIN_W, 0.0), ev["w"])
        self._curl = torch.where(r, sp * C.SPIN_W, getattr(self, "_curl", torch.zeros_like(sp)))
        ev["done"] = ev["done"] | now
        ev["done_now"] = ev["done_now"] | now

    def step(self, rows, n: int = 1, qd=None, tau=None, kp=None, kd=None) -> dict:
        ev = self.ev
        ev["released_now"].zero_()
        ev["done_now"].zero_()
        st = super().step(rows, n=n, qd=qd, tau=tau, kp=kp, kd=kd)
        if self.auto_sheet:
            with self._in():
                go = ev["done_now"] & (ev["fault"] == NONE)
                self.sheet.throw(go, 0, ev["x"].double(), ev["y"].double(), ev["vx"].double(), ev["vy"].double(),
                                 self._curl.double(), fgz=self.fgz)
            self._out()
        return st

    def state(self) -> dict:
        st = super().state()
        if not getattr(self, "_ready", False):
            return st
        q = self.qpos[:, self.rq7[3:]].float()
        st.update(stone_pos=self.qpos[:, self.sq[:3]].float(), stone_quat=self.qpos[:, self.sq[3:]].float(),
                  stone_vel=self.qvel[:, self.sv[:3]].float(), stone_ang_vel=self.qvel[:, self.sv[3:]].float(),
                  pelvis_quat=_rotq(self.q_frame, q), pelvis_gyro=self.qvel[:, self.rv6[3:]].float(),
                  hold=self.eq_active[:, self.eq].clone(), ev=self.ev)
        return st


# ---------------------------------------------------------------------------------------------- layouts
class LayoutSampler:
    """Stones at rest in play for many worlds (curling.py's frame): each a legal position after a throw, apart from
    every other (centres >= 2 R + gap), inside the side lines and the back line, beyond the far hog line. Every range is
    an argument."""

    def __init__(self, device="cpu", seed: int = 0):
        self.dev = torch.device(device)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))

    def _u(self, shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, generator=self.gen, device=self.dev, dtype=torch.float64)

    def sample(self, n: int, yellow=(0, C.N_STONES - 1), red=(0, C.N_STONES), y=(C.HOG_Y + C.R, C.BACK_Y + C.R),
               x=(-C.HALF_W + C.R + 1e-3, C.HALF_W - C.R - 1e-3), house_share: float = 0.5, gap: float = 0.002,
               kd=C.KD_RANGE, tries: int = 200) -> dict:
        """n layouts: per team a count drawn uniformly from yellow / red (team 0 / team 1; inclusive), each stone in
        the house (within HOUSE_R + R of the tee) with probability house_share, else anywhere in the x, y box; kd
        uniform in kd (or a number). Returns x, y (n, CAP), team, alive (n, CAP), kd (n,), counts (n, 2)."""
        dev = self.dev
        cy = torch.randint(yellow[0], yellow[1] + 1, (n,), generator=self.gen, device=dev)
        cr = torch.randint(red[0], red[1] + 1, (n,), generator=self.gen, device=dev)
        if int((cy + cr).max()) > CAP - 1:
            raise ValueError(f"at most {CAP - 1} stones before a throw")
        col = torch.arange(CAP, device=dev)[None, :]
        alive = col < (cy + cr)[:, None]
        team = torch.where(col < cy[:, None], 0, 1).to(torch.int32)
        X = torch.full((n, CAP), 0.0, dtype=torch.float64, device=dev)
        Y = torch.full((n, CAP), -100.0, dtype=torch.float64, device=dev)
        for j in range(CAP):
            need = alive[:, j].clone()
            for _ in range(tries):
                if not bool(need.any()):
                    break
                house = torch.rand(n, generator=self.gen, device=dev) < house_share
                r = (C.HOUSE_R + C.R) * torch.sqrt(self._u(n, 0.0, 1.0))
                phi = self._u(n, 0.0, 2 * math.pi)
                hx, hy = r * torch.cos(phi), C.TEE_Y + r * torch.sin(phi)
                bx, by = self._u(n, *x), self._u(n, *y)
                px, py = torch.where(house, hx, bx), torch.where(house, hy, by)
                ok = (px.abs() + C.R < C.HALF_W) & (py - C.R <= C.BACK_Y) & (py >= C.HOG_Y + C.R)
                ok &= (px >= x[0]) & (px <= x[1]) & (py >= y[0]) & (py <= y[1])
                if j:
                    dd = (X[:, :j] - px[:, None]) ** 2 + (Y[:, :j] - py[:, None]) ** 2
                    ok &= ((dd >= (2 * C.R + gap) ** 2) | ~alive[:, :j]).all(1)
                put = need & ok
                X[:, j] = torch.where(put, px, X[:, j])
                Y[:, j] = torch.where(put, py, Y[:, j])
                need &= ~put
            if bool(need.any()):
                raise RuntimeError("LayoutSampler: no room; widen the area or lower the counts")
        Y = torch.where(alive, Y, 0.0)
        k = torch.as_tensor(kd, dtype=torch.float64, device=dev)
        KD = self._u(n, float(kd[0]), float(kd[1])) if k.dim() else k.expand(n).clone()
        return {"x": X, "y": Y, "team": team, "alive": alive, "kd": KD, "counts": torch.stack([cy, cr], 1)}


__all__ = ["CurlingTwin", "Sheet", "LayoutSampler", "push_rows", "plan_steps", "execution_scatter", "scatter_push",
           "FAULTS", "REMOVED", "CAP", "FCV1"]
