"""ball_gpu: the match's ball, bat and holds on the GPU, batched with the field twin (seat/field_gpu.py FieldTwin). An
optional Engineer tool: the field twin alone has the ball and the bat as free bodies; this module adds what the match
computes in Python around MuJoCo, each number read from the simulator's own files (seat/ball_numbers.json, written by
seat/ball_numbers.py from ball.py, world.py, hands.py, robot_model.py, field.py, referee.py and devworld.py).

Run it with the kit's Python (/opt/train/bin/python):

    import sys; sys.path[:0] = ["/opt/ro/lib", "/opt/ro/sim", "/opt/robot/lib"]
    import ball_gpu as BG                          # torch first (the kit's import-order rule)
    tw = BG.FullTwin(num_envs=256)                 # FieldTwin with the ball's physics (below) and the umpire's calls
                                                   # (umpire_gpu.UmpireMixin); BG.BallTwin: without the umpire
    tw.place()                                     # the match's placing of a pitch: the bat in the batter's hands
    p = BG.PitchSampler(device=tw.dev, seed=0).sample(256, strike_share=0.5)
    tw.launch(torch.arange(256), p["p"], p["v"], p["w"], at_step=50)   # pitches released 0.5 s from now
    st = tw.step(rows)                             # rows (N, 9, 29): one 10 ms control step
    tw.ev[:, BG.FG.EV["bat"]], tw.hit, tw.holder   # what happened: the bat met the ball, the hit, who holds the ball

What runs as in the match (sports/baseball/world.py World.step, hands.py Hands.after_step), per world and per 2 ms
physics step, in the field's frame (x from home towards second base, z up):
  * the flight: before each physics step the air's force and torque on a free ball (ball.aero: drag 0.35, the lift
    curve, the spin decaying over SPIN_TAU) into xfrc_applied, as World._air; MuJoCo Warp's step integrates it with
    the ground, the fence, the net (the match's explicit pairs) and the robots;
  * the bat: a free body held by two equality constraints (the batter's left palm welded, the right palm connected),
    switched per world (eq_active): arm_bat(ids, slot) puts it in that offence slot's hands at its grip (World.arm_bat),
    drop_bat(ids) lets it go and lays it behind the backstop (World.drop_bat);
  * the ball off the bat (World._off_the_bat, ball.impact): the ball's and the bat's motion over the physics step
    swept against each other (swept_touch: the barrel's, the taper's and the handle's radii), the ball put out of the
    bat at the touch, the rigid-body impulse of two free bodies at the touch point (the bat's coefficient of
    restitution falling off from the sweet spot, Coulomb friction: spin off the bat), applied to both bodies'
    velocities; event "bat", tw.hit;
  * the holds (hands.py): a ball entering a glove's pocket within CAPTURE_R, into its opening at most CATCH_MPS
    relative (or trapped at rest against the glove) is caught: welded to the wrist where it is (a weld per world:
    eq_data, eq_solref), drawn into the pocket over SETTLE_S as the weld stiffens; a glove's hold spills over SLIP_N
    on average over GLOVE_WINDOW physics steps, the throwing hand's slips over SLIP_N on its fingers; the throwing
    palm within TRANSFER_R takes the ball from the glove; a fallen robot drops it; a scheduled release
    (schedule_release: a plan's `open`, its timing off by N(0, SIGMA_T)) lets it go with the hand's state at that
    instant; for CLEAR_S after a release the ball meets neither the glove nor the hands of the robot that let it go;
    events "catch", "transfer", "release", "slip", "drop";
  * the ball touching the ground, the fence, the net or a robot: events "ball_ground", "ball_fence", "ball_net",
    "ball_robot" (who) from MuJoCo Warp's contacts of the step.
State for the umpire: holder (N,) the robot holding the ball (-1 none), hold_side (N,) 0 glove 1 throwing hand,
bat_slot (N,) the offence slot holding the bat (-1 none), hit (dict of the last bat contact per world: n, s, cor,
exit, point, impulse), released (the last release: robot, n, v).

What is not the match (its effect: the agreement below):
  * float32 MuJoCo Warp for the ball's integration (the impact and the holds' logic in float64 torch);
  * CLEAR_S: MuJoCo Warp cannot change a geom's contact bits per world, so for those 0.1 s the releasing robot's
    glove and hand geoms are made soft in that world instead (impedance 1e-4, stiffness and damping ~0: the ball
    passes through them; they meet the ground and the other robots as softly then) and their contacts with the ball
    are not reported;
  * after a bat contact the match refreshes the step's kinematics and contacts (mj_fwdPosition); the twin keeps the
    step's (the holds' checks of that step see the ball before it was put out of the bat).

PitchSampler: incoming pitches in the field's frame, released from the pitcher's hand at the practice world's
pitching machine's point (devworld.RELEASE from the pitcher at field.MOUND) and aimed (the twin's own flight, spin
included) to cross the plate's middle plane (x = field.ZONE_X) at a point drawn in the ranges you give: strikes()
in the zone (field.in_zone), balls() outside it, sample(n, strike_share) both. Every range (speed, crossing point,
release point, spin, direction scatter) is an argument; the defaults are the pitching machine's bounds.

Agreement with the match's world (the sport's seat/ball_parity.py: the same state and commands, the joint sensing off,
256 cases each; an RTX PRO 6000, the kit 0.2.0): the flight within 0.05 mm (p95) to its first contact and that
contact (ground, fence or net) at the same control step; the bat met in the same cases (99 %), the exit velocity
within 0.17 m/s (p95) and the contact point within 1.2 mm; the same catches at the same step, the ball held within
0.12 mm; the same releases and slips, the release speed within 0.007 m/s. 4096 worlds with a
pitch every second: 5900 world control steps per second (FieldTwin alone: 6200 in the same run).
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import field_gpu as FG  # noqa: E402  (torch, torch._dynamo, then warp / mujoco_warp: keep this first)
import umpire_gpu as UG  # noqa: E402

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

with open(os.path.join(HERE, "ball_numbers.json")) as _fh:
    NUM = json.load(_fh)
B, W_, BT, HD, SL, FD, RL, MC = (NUM[k] for k in ("ball", "world", "bat", "hands", "slots", "field", "release",
                                                    "machine"))
H = W_["H"]                                      # s: the physics step
G = W_["GRAVITY"]
DEFENCE, OFFENCE = SL["DEFENCE"], SL["OFFENCE"]
NF = len(DEFENCE)
F64 = torch.float64
GLOVE, HAND = 0, 1                               # hold_side
MACHINE_EXCLUDE_S = 0.5                          # s: devworld.Machine: the pitcher's glove ignores its pitch this long
SOFT_IMP = 1e-4                                  # the releasing robot's glove and hands' impedance during CLEAR_S
SOFT_REF = -1e-12                                # and their solref (direct: stiffness and damping ~0; a standard solref
                                                 # scales its stiffness by 1 / impedance^2 and would push the ball out)


# ---------------------------------------------------------------------------------------------- the flight
def c_lift(s: torch.Tensor) -> torch.Tensor:
    """ball.c_lift: the lift coefficient at spin factor s = r w / v."""
    return torch.where(s < 0.1, 1.5 * s, 0.09 + 0.6 * s)


def aero(v: torch.Tensor, w: torch.Tensor):
    """ball.aero on tensors (..., 3): the air's force (N) and torque (N m) at velocity v and spin w (world frame)."""
    sp = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    wm = torch.linalg.vector_norm(w, dim=-1, keepdim=True)
    f = -B["K_DRAG"] * sp * v
    ok = (sp > 1e-9) & (wm > 1e-9)
    s = B["RADIUS"] * wm / sp.clamp_min(1e-12)
    lift = B["K_LIFT"] * c_lift(s) * sp / wm.clamp_min(1e-12) * torch.cross(w, v, dim=-1)
    f = f + torch.where(ok, lift, torch.zeros_like(lift))
    return f, -B["INERTIA"] / B["SPIN_TAU"] * w


def ball_step(p, v, w, h: float = H):
    """One physics step of a free ball as MuJoCo integrates it (gravity and aero's force and torque over the ball's
    mass and inertia, semi-implicit Euler: the velocity first, then the position with it)."""
    f, tau = aero(v, w)
    a = f / B["MASS"]
    a = torch.cat([a[..., :2], a[..., 2:] + G], -1)
    v1 = v + h * a
    return p + h * v1, v1, w + h * tau / B["INERTIA"]


@wp.kernel
def _cross_kernel(p0: wp.array2d(dtype=wp.float64), v0: wp.array2d(dtype=wp.float64),
                  w0: wp.array2d(dtype=wp.float64), x_plane: wp.float64, n_max: int, h: wp.float64,
                  k_drag: wp.float64, k_lift: wp.float64, mass: wp.float64, radius: wp.float64, spin_k: wp.float64,
                  grav: wp.float64,
                  cross: wp.array2d(dtype=wp.float64), vel: wp.array2d(dtype=wp.float64), t: wp.array(dtype=wp.float64),
                  ground: wp.array(dtype=wp.int32), ok: wp.array(dtype=wp.int32)):
    i = wp.tid()
    zero = wp.float64(0.0)
    px = p0[i, 0]
    py = p0[i, 1]
    pz = p0[i, 2]
    vx = v0[i, 0]
    vy = v0[i, 1]
    vz = v0[i, 2]
    wx = w0[i, 0]
    wy = w0[i, 1]
    wz = w0[i, 2]
    ok[i] = 0
    ground[i] = 0
    t[i] = wp.float64(-1.0)
    k = int(0)
    while k < n_max:
        sp = wp.sqrt(vx * vx + vy * vy + vz * vz)
        wm = wp.sqrt(wx * wx + wy * wy + wz * wz)
        ax = -k_drag * sp * vx / mass
        ay = -k_drag * sp * vy / mass
        az = -k_drag * sp * vz / mass + grav
        if sp > wp.float64(1e-9) and wm > wp.float64(1e-9):
            s = radius * wm / sp
            cl = wp.float64(0.0)
            if s < wp.float64(0.1):
                cl = wp.float64(1.5) * s
            else:
                cl = wp.float64(0.09) + wp.float64(0.6) * s
            c = k_lift * cl * sp / wm / mass
            ax = ax + c * (wy * vz - wz * vy)
            ay = ay + c * (wz * vx - wx * vz)
            az = az + c * (wx * vy - wy * vx)
        vx = vx + h * ax
        vy = vy + h * ay
        vz = vz + h * az
        qx = px + h * vx
        qy = py + h * vy
        qz = pz + h * vz
        wx = wx - h * spin_k * wx
        wy = wy - h * spin_k * wy
        wz = wz - h * spin_k * wz
        if qz < radius and ground[i] == 0:
            ground[i] = 1                                   # it touched the ground first
        if px > x_plane and qx <= x_plane:
            f = (px - x_plane) / (px - qx)
            cross[i, 0] = x_plane
            cross[i, 1] = py + f * (qy - py)
            cross[i, 2] = pz + f * (qz - pz)
            vel[i, 0] = vx
            vel[i, 1] = vy
            vel[i, 2] = vz
            t[i] = (wp.float64(k) + f) * h
            ok[i] = 1
            return
        px = qx
        py = qy
        pz = qz
        k = k + 1
    cross[i, 0] = zero


def to_plane(p, v, w=None, x_plane: float = FD["ZONE_X"], max_s: float = 3.0) -> dict:
    """The ball-only flight of every (p, v, w) (N, 3) as the twin flies it (ball_step at the physics step, float64,
    one Warp kernel, a thread per ball) until its centre crosses the plane x = x_plane going towards home, the ground
    not stopping it: cross (N, 3) where it crosses, vel there, t (s), ground (it came within its radius of the ground
    before), ok (it crossed within max_s)."""
    N, dev = p.shape[0], p.device
    w = torch.zeros_like(p) if w is None else w
    out = {"cross": torch.zeros(N, 3, dtype=F64, device=dev), "vel": torch.zeros(N, 3, dtype=F64, device=dev),
           "t": torch.zeros(N, dtype=F64, device=dev), "ground": torch.zeros(N, dtype=torch.int32, device=dev),
           "ok": torch.zeros(N, dtype=torch.int32, device=dev)}
    if N == 0:
        return out
    wp.init()                                         # idempotent: the sampler may run before any twin is built
    a = [x.to(F64).contiguous() for x in (p, v, w)]
    Wt = wp.from_torch
    if dev.type == "cuda":
        torch.cuda.current_stream(dev).synchronize()
    wd = "cpu" if dev.type == "cpu" else f"cuda:{dev.index or 0}"
    wp.launch(_cross_kernel, dim=N, device=wd,
              inputs=[Wt(a[0]), Wt(a[1]), Wt(a[2]), float(x_plane), int(round(max_s / H)), float(H), float(B["K_DRAG"]),
                      float(B["K_LIFT"]), float(B["MASS"]), float(B["RADIUS"]), float(1.0 / B["SPIN_TAU"]), float(G)],
              outputs=[Wt(out["cross"]), Wt(out["vel"]), Wt(out["t"]), Wt(out["ground"]), Wt(out["ok"])])
    if dev.type == "cuda":
        wp.synchronize_device(wd)
    out["ground"], out["ok"] = out["ground"].bool(), out["ok"].bool()
    return out


def in_zone(y: torch.Tensor, z: torch.Tensor, r: float = B["RADIUS"]) -> torch.Tensor:
    """field.in_zone on tensors: does a ball centred at (y, z) as it crosses x = ZONE_X touch the strike zone?"""
    return (y.abs() <= FD["ZONE_HALF"] + r) & (z >= FD["ZONE_LO"] - r) & (z <= FD["ZONE_HI"] + r)


# ---------------------------------------------------------------------------------------------- the bat
BAT_R = torch.tensor(W_["BAT_R"], dtype=F64)     # (end s, radius) along the bat: handle, taper, barrel


def bat_radius(s: torch.Tensor) -> torch.Tensor:
    """world.bat_radius on tensors: the bat's radius at s m from the knob."""
    ends, rad = BAT_R[:, 0].to(s.device), BAT_R[:, 1].to(s.device)
    idx = (s[..., None] > ends + 1e-9).sum(-1).clamp(max=len(ends) - 1)
    return rad[idx]


def cor(s: torch.Tensor) -> torch.Tensor:
    """ball.cor on tensors: the bat's coefficient of restitution at s m from the knob."""
    return torch.clamp(B["E0"] - B["E_K"] * (s - BT["SWEET"]) ** 2, min=B["E_MIN"])


def _dot(a, b):
    return (a * b).sum(-1)


def swept_touch(c0, k0, a0, c1, k1, a1):
    """world.swept_touch on tensors (N, 3), float64: the ball's first touch of the bat within a physics step, the
    ball's centre moved linearly from c0 to c1 and the bat's knob and axis from (k0, a0) to (k1, a1). Returns ok (N,),
    tau (its share of the step), s (its point on the bat), gap (the ball's centre less the axis's point at s)."""
    L, R = BT["length"], B["RADIUS"]
    N, dev = c0.shape[0], c0.device
    s = torch.clamp(_dot(c1 - k1, a1), 0.0, L)
    live = torch.ones(N, dtype=torch.bool, device=dev)      # still iterating
    none = torch.zeros(N, dtype=torch.bool, device=dev)     # returned None inside the loop
    out_tau = torch.zeros(N, dtype=F64, device=dev)
    out_s, out_gap = s.clone(), torch.zeros(N, 3, dtype=F64, device=dev)
    out_disc = torch.zeros(N, dtype=F64, device=dev)
    for i in range(4):
        g0 = c0 - (k0 + s[:, None] * a0)
        dg = c1 - (k1 + s[:, None] * a1) - g0
        rho = bat_radius(s) + R
        A, Bq, C = _dot(dg, dg), _dot(g0, dg), _dot(g0, g0) - rho * rho
        bad = live & ((C <= 0.0) | (A < 1e-12))
        none |= bad
        live &= ~bad
        disc = Bq * Bq - A * C
        As = torch.where(A < 1e-12, torch.ones_like(A), A)
        tau = torch.where(disc >= 0.0, (-Bq - torch.sqrt(disc.clamp_min(0.0))) / As, -Bq / As)
        t = torch.clamp(tau, 0.0, 1.0)[:, None]
        at = a0 + t * (a1 - a0)
        st = torch.clamp(_dot(c0 + t * (c1 - c0) - (k0 + t * (k1 - k0)), at) /
                         torch.linalg.vector_norm(at, dim=-1).clamp_min(1e-12), 0.0, L)
        stop = live & (((st - s).abs() < 1e-5) | (i == 3))
        out_tau = torch.where(stop, tau, out_tau)
        out_s = torch.where(stop, s, out_s)
        out_gap = torch.where(stop[:, None], g0 + tau[:, None] * dg, out_gap)
        out_disc = torch.where(stop, disc, out_disc)
        live &= ~stop
        s = torch.where(live, st, s)
    ok = ~none & (out_disc >= 0.0) & (out_tau >= 0.0) & (out_tau <= 1.0)
    return ok, out_tau, out_s, out_gap


def quat_mat(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) of unit quaternions (..., 4) wxyz."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return q * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=q.dtype, device=q.device)


def _skew(r: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(r[..., 0])
    x, y, w = r.unbind(-1)
    return torch.stack([z, -w, y, w, z, -x, -y, x, z], -1).reshape(*r.shape[:-1], 3, 3)


def collision_matrix(mass, inv_inertia_w, r):
    """The velocity change (3 x 3) at a point r from a free body's centre of mass per unit impulse there: the body's
    J M^-1 J' (ball.impact's K for one free body), 1/m I - [r]x I^-1 [r]x, with I^-1 in the world frame."""
    S = _skew(r)
    eye = torch.eye(3, dtype=r.dtype, device=r.device).expand(*r.shape[:-1], 3, 3)
    return eye / mass[..., None, None] - S @ inv_inertia_w @ S


def impulse(u, n, K, e, mu: float = B["MU"]):
    """ball.impact's law on tensors: u the ball's point's velocity relative to the bat's, n the unit normal from the
    bat to the ball, K the collision matrix (both bodies'), e the restitution. Returns (ok, P): ok where they approach
    (u.n < 0), P the impulse on the ball (sticking within the friction cone, else sliding friction mu along the
    initial slip)."""
    un = _dot(u, n)
    ok = un < 0.0
    target = (-e * un)[:, None] * n
    P = torch.linalg.solve(K, (target - u)[..., None])[..., 0]
    pn = _dot(P, n)
    pt = P - pn[:, None] * n
    slide = torch.linalg.vector_norm(pt, dim=-1) > mu * pn
    ut = u - un[:, None] * n
    tdir = ut / torch.linalg.vector_norm(ut, dim=-1, keepdim=True).clamp_min(1e-12)
    dirn = n - mu * tdir
    den = _dot(n, (K @ dirn[..., None])[..., 0])
    pn2 = -(1.0 + e) * un / torch.where(den.abs() < 1e-30, torch.ones_like(den), den)
    P = torch.where(slide[:, None], pn2[:, None] * dirn, P)
    return ok, P


# ---------------------------------------------------------------------------------------------- the twin
class BallMixin:
    """The ball's physics on FieldTwin's hooks (module docstring). Mix it in before FieldTwin: BallTwin."""

    # ------------------------------------------------------------------ setup
    def _setup_physics(self):
        super()._setup_physics()
        m, dev, N = self.m, self.dev, self.n_envs
        L = torch.long
        pre = SL["prefixes"]
        idx = lambda o, name: mujoco.mj_name2id(m, o, name)  # noqa: E731
        O = mujoco.mjtObj
        # the bat's equalities per offence slot, the holds' welds per defence robot
        self.bat_eq = torch.tensor([[idx(O.mjOBJ_EQUALITY, pre[i] + "bat_left"), idx(O.mjOBJ_EQUALITY, pre[i] + "bat_right")]
                                    for i in OFFENCE], device=dev, dtype=L)            # (4, 2)
        self.bat_wrist = torch.tensor([idx(O.mjOBJ_BODY, pre[i] + "left_wrist_yaw_link") for i in OFFENCE], device=dev,
                                      dtype=L)
        self.slot_of = {i: k for k, i in enumerate(OFFENCE)}
        self.hold_eq = torch.tensor([[idx(O.mjOBJ_EQUALITY, f"{pre[i]}{s}_ball") for s in ("glove", "hand")]
                                     for i in DEFENCE], device=dev, dtype=L)            # (5, 2)
        self.wrist = torch.tensor([[idx(O.mjOBJ_BODY, f"{pre[i]}{s}_wrist_yaw_link") for s in ("left", "right")]
                                   for i in DEFENCE], device=dev, dtype=L)              # (5, 2): glove, hand
        self.pocket = torch.tensor([idx(O.mjOBJ_SITE, pre[i] + "pocket") for i in DEFENCE], device=dev, dtype=L)
        for t_ in (self.bat_eq, self.bat_wrist, self.hold_eq, self.wrist, self.pocket):
            if int(t_.min()) < 0:
                raise KeyError("the field model lacks the bat's or the holds' parts")
        self.def_robot = torch.tensor(DEFENCE, device=dev, dtype=L)
        self.fielder_of = torch.full((SL["N"],), -1, dtype=L, device=dev)                # robot -> defence index
        self.fielder_of[self.def_robot] = torch.arange(NF, device=dev)
        # geoms: the gloves' parts (per defence robot), the geoms each robot's glove and hands meet the ball with
        gname = [mujoco.mj_id2name(m, O.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
        self.glove_of_geom = torch.full((m.ngeom,), -1, dtype=L, device=dev)           # geom -> defence index
        for f, i in enumerate(DEFENCE):
            for gg in SL["GLOVE_GEOMS"]:
                self.glove_of_geom[gname.index(pre[i] + gg)] = f
        ball_bit = int(m.geom_contype[self.ball_geom])

        def under(b, root):
            while b not in (0, root):
                b = int(m.body_parentid[b])
            return b == root
        clear = torch.zeros(NF, m.ngeom, dtype=torch.bool, device=dev)
        for f in range(NF):
            roots = [int(x) for x in self.wrist[f]]
            for g in range(m.ngeom):
                if m.geom_conaffinity[g] & ball_bit and any(under(int(m.geom_bodyid[g]), r) for r in roots):
                    clear[f, g] = True
        self.clear_geoms = clear                                                         # (5, ngeom)
        kind = torch.full((m.ngeom,), -1, dtype=L, device=dev)                          # the ball meets: robot i, or
        kind = torch.where(self.robot_of_geom >= 0, self.robot_of_geom, kind)            # GROUND / FENCE / NET
        for g, nm in enumerate(gname):
            if nm == "ground":
                kind[g] = W_["GROUND"]
            elif nm.startswith("fence"):
                kind[g] = W_["FENCE"]
            elif nm == "net":
                kind[g] = W_["NET"]
        self.geom_kind = kind
        # the bat's and the ball's mass properties (free bodies: their collision matrices are their own)
        bb, ba = self.bat_body, self.ball_body
        self.bat_mass = float(m.body_mass[bb])
        self.bat_ipos = torch.as_tensor(m.body_ipos[bb], dtype=F64, device=dev)
        self.bat_iquat = torch.as_tensor(m.body_iquat[bb], dtype=F64, device=dev)
        self.bat_inertia = torch.as_tensor(m.body_inertia[bb], dtype=F64, device=dev)
        self.ball_mass = float(m.body_mass[ba])
        self.ball_inertia = torch.as_tensor(m.body_inertia[ba], dtype=F64, device=dev)
        for j in (int(m.body_jntadr[bb]), int(m.body_jntadr[ba])):
            d0 = int(m.jnt_dofadr[j])
            if np.any(m.dof_armature[d0:d0 + 6]) or np.any(m.dof_damping[d0:d0 + 6]):
                raise ValueError("the ball's and the bat's free joints must have no armature or damping")
        # per world model fields: the welds' data and stiffness (holds), the glove and hands' softness (CLEAR_S)
        with wp.ScopedDevice(self.wp_device):
            for name in ("eq_data", "eq_solref", "geom_solimp", "geom_solmix", "geom_solref"):
                a = getattr(self.wm, name)
                host = a.numpy()
                host = np.tile(host[:1], (N,) + (1,) * (host.ndim - 1)) if host.shape[0] == 1 else host
                setattr(self.wm, name, wp.array(host, dtype=a.dtype))
        t = wp.to_torch
        self.eq_data_t = t(self.wm.eq_data)                     # (N, neq, 11)
        self.eq_solref_t = t(self.wm.eq_solref)                 # (N, neq, 2)
        self.solimp_t = t(self.wm.geom_solimp)                  # (N, ngeom, 5)
        self.solmix_t = t(self.wm.geom_solmix)                  # (N, ngeom)
        self.solref_t = t(self.wm.geom_solref)                  # (N, ngeom, 2)
        self.solimp0 = self.solimp_t[0].clone()
        self.solmix0 = self.solmix_t[0].clone()
        self.solref0 = self.solref_t[0].clone()
        self.soft_ref = torch.full((2,), SOFT_REF, device=dev, dtype=self.solref_t.dtype)
        self.soft_imp = torch.tensor([SOFT_IMP, SOFT_IMP, float(self.solimp0[0, 2]), 0.5, 2.0], device=dev,
                                     dtype=self.solimp_t.dtype)
        self.xmat_t = t(self.wd.xmat)                           # (N, nbody, 3, 3)
        self.cvel_t = t(self.wd.cvel)                           # (N, nbody, 6): angular, linear at the subtree's com
        self.subtree_com_t = t(self.wd.subtree_com)
        self.site_xmat_t = t(self.wd.site_xmat)
        self.qacc_t = t(self.wd.qacc)
        self.body_root = torch.as_tensor(m.body_rootid, device=dev, dtype=L)
        self.hold_pt = torch.tensor([HD["hold_glove"], HD["hold_hand"]], dtype=F64, device=dev)   # (2, 3)
        self.nW = int(HD["GLOVE_WINDOW"])
        self._ball_state_init()

    def _ball_state_init(self):
        N, dev, L = self.n_envs, self.dev, torch.long
        z = lambda *s, dt=F64: torch.zeros(N, *s, dtype=dt, device=dev)  # noqa: E731
        self.holder = torch.full((N,), -1, dtype=L, device=dev)
        self.hold_side = torch.zeros(N, dtype=L, device=dev)
        self.bat_slot = torch.full((N,), -1, dtype=L, device=dev)
        self.settle_end = torch.full((N,), -1, dtype=L, device=dev)
        self.settle_start = z(3)
        self.excluded = torch.full((N, SL["N"]), -1, dtype=L, device=dev)           # robot -> step its glove takes again
        self.rel_on = torch.zeros(N, dtype=torch.bool, device=dev)                   # a scheduled release
        self.rel_at, self.rel_robot = z(), torch.zeros(N, dtype=L, device=dev)
        self.clear_robot = torch.full((N,), -1, dtype=L, device=dev)
        self.clear_until = torch.zeros(N, dtype=L, device=dev)
        self.last_n = torch.full((N,), -1, dtype=L, device=dev)
        self.last_x = z(9)
        self.gload, self.gcount = z(self.nW), torch.zeros(N, dtype=L, device=dev)
        self.entered = torch.full((N, NF), -1, dtype=torch.int8, device=dev)          # -1 out, 0 too fast, 1 slow enough
        self.bat_last_ok = torch.zeros(N, dtype=torch.bool, device=dev)
        self.bat_last = z(9)                                                           # ball centre, knob, axis
        self.released = {"robot": torch.full((N,), -1, dtype=L, device=dev), "n": torch.full((N,), -1, dtype=L, device=dev),
                         "v": z(3)}
        self.hit = {"n": torch.full((N,), -1, dtype=L, device=dev), "s": z(), "cor": z(), "exit": z(3), "point": z(3),
                    "impulse": z(3)}
        self._pend = torch.zeros(N, dtype=torch.bool, device=dev)                     # launches at a control step
        self._pend_k = torch.zeros(N, dtype=L, device=dev)
        self._pend_x = z(9)
        self._pend_robot = torch.full((N,), -1, dtype=L, device=dev)

    # ------------------------------------------------------------------ reading the world
    def _bq(self):
        return self.qpos[:, self.ball_q]

    def _ball_pos(self):
        return self.qpos[:, self.ball_q[:3]].to(F64)

    def _ball_vel(self):
        return self.qvel[:, self.ball_v[:3]].to(F64)

    def ball_spin_world(self):
        """The ball's spin in the world's frame (World.ball_spin)."""
        Rb = quat_mat(self.qpos[:, self.ball_q[3:]].to(F64))
        return (Rb @ self.qvel[:, self.ball_v[3:]].to(F64)[..., None])[..., 0]

    def _ball_xstate(self):
        """hands.Hands._state: the ball's position, linear velocity and spin (its free joint's, the spin local)."""
        return torch.cat([self._ball_pos(), self.qvel[:, self.ball_v].to(F64)], -1)

    def bat_axis(self):
        """World.bat_axis: the bat's knob point and unit axis (knob -> tip) now, from its free joint, per world."""
        q = self.qpos[:, self.bat_q].to(F64)
        Rb = quat_mat(q[:, 3:])
        knob = q[:, :3] + Rb[:, :, 2] * BT["grip_left"]
        return knob, -Rb[:, :, 2]

    def _vel_at(self, body: torch.Tensor, point: torch.Tensor):
        """mj_objectVelocity (world orientation) of bodies body (N,) at points (N, 3): (angular, linear), from cvel as
        it is (after a physics step: the step's start, as the match reads it)."""
        ar = torch.arange(self.n_envs, device=self.dev)
        cv = self.cvel_t[ar, body].to(F64)
        com = self.subtree_com_t[ar, self.body_root[body]].to(F64)
        ang, lin = cv[:, :3], cv[:, 3:]
        return ang, lin - torch.cross(point - com, ang, dim=-1)

    # ------------------------------------------------------------------ the bat
    def arm_bat(self, ids, slot: int = SL["BATTER"]):
        """World.arm_bat: the bat in offence slot `slot`'s hands in worlds ids (its left palm's grip pose; that slot's
        two constraints on, the others' off)."""
        ids = torch.as_tensor(ids, device=self.dev).long().reshape(-1)
        k = self.slot_of[int(slot)]
        with wp.ScopedDevice(self.wp_device):
            mjw.kinematics(self.wm, self.wd)
        b = int(self.bat_wrist[k])
        Rw = self.xmat_t[ids, b].to(F64)
        pos = self.xpos[ids, b].to(F64) + (Rw @ torch.tensor(BT["PALM"], dtype=F64, device=self.dev))
        q = quat_mul(self.xquat[ids, b].to(F64), torch.tensor(BT["GRIP"], dtype=F64, device=self.dev).expand(len(ids), 4))
        self.qpos[ids[:, None], self.bat_q[None, :3]] = pos.to(self.qpos.dtype)
        self.qpos[ids[:, None], self.bat_q[None, 3:]] = q.to(self.qpos.dtype)
        self.qvel[ids[:, None], self.bat_v[None]] = 0.0
        on = torch.zeros(len(OFFENCE), 2, dtype=torch.bool, device=self.dev)
        on[k] = True
        self.eq_active[ids[:, None], self.bat_eq.reshape(-1)[None]] = on.reshape(-1).expand(len(ids), -1)
        self.bat_slot[ids] = int(slot)
        self.bat_last_ok[ids] = False
        with wp.ScopedDevice(self.wp_device):
            mjw.kinematics(self.wm, self.wd)

    def drop_bat(self, ids):
        """World.drop_bat: the bat let go in worlds ids, laid still behind the backstop at once."""
        ids = torch.as_tensor(ids, device=self.dev).long().reshape(-1)
        self.eq_active[ids[:, None], self.bat_eq.reshape(-1)[None]] = False
        self.bat_slot[ids] = -1
        pos = torch.tensor([FD["BACKSTOP"] - 1.0, 1.5, BT["r_barrel"] + 0.005], dtype=self.qpos.dtype, device=self.dev)
        self.qpos[ids[:, None], self.bat_q[None, :3]] = pos
        self.qpos[ids[:, None], self.bat_q[None, 3:]] = torch.tensor(W_["BAT_DOWN"], dtype=self.qpos.dtype,
                                                                     device=self.dev)
        self.qvel[ids[:, None], self.bat_v[None]] = 0.0
        self.bat_last_ok[ids] = False

    def _off_the_bat(self):
        """World._off_the_bat for every world: the impulse of the ball meeting the bat this physics step."""
        last_ok, self.bat_last_ok = self.bat_last_ok, torch.zeros_like(self.bat_last_ok)
        c = self._ball_pos()
        far = c - self.qpos[:, self.bat_q[:3]].to(F64)
        near = (self.holder < 0) & (_dot(far, far) <= W_["BAT_REACH"] ** 2)
        if not bool(near.any()):
            return
        knob, a = self.bat_axis()
        self.bat_last_ok = near
        new_last = torch.cat([c, knob, a], -1)
        last = self.bat_last
        self.bat_last = torch.where(near[:, None], new_last, self.bat_last)
        jump = torch.maximum(torch.linalg.vector_norm(c - last[:, :3], dim=-1),
                             torch.linalg.vector_norm(knob - last[:, 3:6], dim=-1))
        swept = near & last_ok & (jump < W_["BAT_JUMP"])
        L = BT["length"]
        tok, _, ts, tgap = swept_touch(last[:, :3], last[:, 3:6], last[:, 6:9], c, knob, a)
        touch = swept & tok
        inner = touch & (ts > 0.0) & (ts < L)
        tgap = torch.where(inner[:, None], tgap - _dot(tgap, a)[:, None] * a, tgap)
        s0 = torch.clamp(_dot(c - knob, a), 0.0, L)
        gap0 = c - (knob + s0[:, None] * a)
        s = torch.where(touch, ts, s0)
        gap = torch.where(touch[:, None], tgap, gap0)
        p = knob + s[:, None] * a
        dist = torch.linalg.vector_norm(gap, dim=-1)
        r = bat_radius(s)
        meet = near & ~((dist < 1e-9) | (~touch & (dist > r + B["RADIUS"])))
        if not bool(meet.any()):
            return
        n = gap / dist.clamp_min(1e-12)[:, None]
        cnew = p + (r + B["RADIUS"])[:, None] * n                       # at the touch: out of the barrel
        point = p + r[:, None] * n
        e = cor(s)
        # the two free bodies' velocities at the point and their collision matrices
        qb = self.qpos[:, self.ball_q].to(F64)
        vb = self.qvel[:, self.ball_v].to(F64)
        Rball = quat_mat(qb[:, 3:])
        wball = (Rball @ vb[:, 3:, None])[..., 0]
        qB = self.qpos[:, self.bat_q].to(F64)
        vB = self.qvel[:, self.bat_v].to(F64)
        RB = quat_mat(qB[:, 3:])
        wbat = (RB @ vB[:, 3:, None])[..., 0]
        comB = qB[:, :3] + (RB @ self.bat_ipos)
        v_ball_pt = vb[:, :3] + torch.cross(wball, point - cnew, dim=-1)           # the ball's origin is its centre
        v_bat_pt = vB[:, :3] + torch.cross(wbat, point - qB[:, :3], dim=-1)
        u = v_ball_pt - v_bat_pt
        RI = RB @ quat_mat(self.bat_iquat)                                         # the bat's principal axes, world
        IinvB = RI @ torch.diag_embed(1.0 / self.bat_inertia).expand(self.n_envs, 3, 3) @ RI.transpose(-1, -2)
        Iinvb = (1.0 / self.ball_inertia[0]) * torch.eye(3, dtype=F64, device=self.dev).expand(self.n_envs, 3, 3)
        mb = torch.full((self.n_envs,), self.ball_mass, dtype=F64, device=self.dev)
        mB = torch.full((self.n_envs,), self.bat_mass, dtype=F64, device=self.dev)
        rb, rB = point - cnew, point - comB
        K = collision_matrix(mb, Iinvb, rb) + collision_matrix(mB, IinvB, rB)
        ok, P = impulse(u, n, K, e)
        hit = meet & ok
        if not bool(hit.any()):
            return
        # the impulses: +P on the ball at the point, -P on the bat
        dvb = P / self.ball_mass
        dwb = (Iinvb @ torch.cross(rb, P, dim=-1)[..., None])[..., 0]
        dvcB = -P / self.bat_mass
        dwB = (IinvB @ torch.cross(rB, -P, dim=-1)[..., None])[..., 0]
        dvoB = dvcB + torch.cross(dwB, qB[:, :3] - comB, dim=-1)                  # the bat's origin's velocity
        nb = torch.cat([vb[:, :3] + dvb, vb[:, 3:] + (Rball.transpose(-1, -2) @ dwb[..., None])[..., 0]], -1)
        nB = torch.cat([vB[:, :3] + dvoB, vB[:, 3:] + (RB.transpose(-1, -2) @ dwB[..., None])[..., 0]], -1)
        hm = hit[:, None]
        dt = self.qvel.dtype
        self.qvel[:, self.ball_v] = torch.where(hm, nb.to(dt), self.qvel[:, self.ball_v])
        self.qvel[:, self.bat_v] = torch.where(hm, nB.to(dt), self.qvel[:, self.bat_v])
        self.qpos[:, self.ball_q[:3]] = torch.where(hm, cnew.to(dt), self.qpos[:, self.ball_q[:3]])
        self.bat_last = torch.where(hm, torch.cat([cnew, knob, a], -1), self.bat_last)
        H_ = self.hit
        H_["n"] = torch.where(hit, self.n_phys, H_["n"])
        H_["s"] = torch.where(hit, s, H_["s"])
        H_["cor"] = torch.where(hit, e, H_["cor"])
        H_["exit"] = torch.where(hm, nb[:, :3], H_["exit"])
        H_["point"] = torch.where(hm, point, H_["point"])
        H_["impulse"] = torch.where(hm, P, H_["impulse"])
        self.emit("bat", hit, torch.where(self.bat_slot >= 0, self.bat_slot, SL["BATTER"]))

    # ------------------------------------------------------------------ contacts
    def _contacts(self):
        """The ball's contacts of this physics step per world: (N, ngeom-kinds) as masks: touches of the ground, the
        fence, the net, each robot; and the defence robots whose glove the ball touches (N, 5). The releasing robot's
        glove and hands during CLEAR_S are left out (the match's ball does not meet them then)."""
        N, dev = self.n_envs, self.dev
        con = self.wd.contact
        geom = wp.to_torch(con.geom).view(-1, 2).long()
        wid = wp.to_torch(con.worldid).long()
        n = wp.to_torch(self.wd.nacon).long()[0]
        valid = torch.arange(geom.shape[0], device=dev) < n
        g0, g1 = geom[:, 0], geom[:, 1]
        isb = valid & ((g0 == self.ball_geom) | (g1 == self.ball_geom))
        other = torch.where(g0 == self.ball_geom, g1, g0).clamp_min(0)
        w = wid.clamp(0, N - 1)
        cr = self.clear_robot[w]
        cleared = (cr >= 0) & self.clear_geoms[self.fielder_of[cr.clamp_min(0)].clamp_min(0), other] & \
            (self.robot_of_geom[other] == cr)
        isb = isb & ~cleared
        kind = self.geom_kind[other]
        out = {}
        for name, k in (("ground", W_["GROUND"]), ("fence", W_["FENCE"]), ("net", W_["NET"])):
            hit = torch.zeros(N, dtype=torch.bool, device=dev)
            sel = isb & (kind == k)
            hit[w[sel]] = True
            out[name] = hit
        rob = torch.zeros(N, SL["N"], dtype=torch.bool, device=dev)
        sel = isb & (kind >= 0) & (kind < SL["N"])
        rob[w[sel], kind[sel]] = True
        out["robot"] = rob
        gl = torch.zeros(N, NF, dtype=torch.bool, device=dev)
        gf = self.glove_of_geom[other]
        sel = isb & (gf >= 0)
        gl[w[sel], gf[sel]] = True
        out["glove"] = gl
        return out

    # ------------------------------------------------------------------ the holds
    def _weld(self, mask, f, side, rel_pos, rel_quat, solref: float):
        """hands.Hands._weld in the worlds of mask: defence robot index f (N,), side (N,) its glove or hand."""
        ids = torch.nonzero(mask).flatten()
        if len(ids) == 0:
            return
        e = self.hold_eq[f[ids], side[ids]]
        self.eq_active[ids[:, None], self.hold_eq.reshape(-1)[None]] = False
        dt = self.eq_data_t.dtype
        self.eq_data_t[ids, e, 0:3] = 0.0
        self.eq_data_t[ids, e, 3:6] = rel_pos[ids].to(dt)
        self.eq_data_t[ids, e, 6:10] = rel_quat[ids].to(dt)
        self.eq_solref_t[ids, e, 0] = float(solref)
        self.eq_solref_t[ids, e, 1] = 1.0
        self.eq_active[ids, e] = True
        self.holder[ids] = self.def_robot[f[ids]]
        self.hold_side[ids] = side[ids]

    def _relative(self, f, side):
        """hands.Hands._relative: the ball's pose in the wrist link's frame now (N, 3), (N, 4)."""
        ar = torch.arange(self.n_envs, device=self.dev)
        b = self.wrist[f, side]
        Rw = self.xmat_t[ar, b].to(F64)
        pos = (Rw.transpose(-1, -2) @ (self.xpos[ar, self.ball_body].to(F64) - self.xpos[ar, b].to(F64))[..., None])[..., 0]
        q = quat_mul(quat_conj(self.xquat[ar, b].to(F64)), self.xquat[ar, self.ball_body].to(F64))
        return pos, q

    def _take(self, mask, n, f, side):
        """hands.Hands._take: welded softly where the ball is, drawn to the hold point over SETTLE_S."""
        self.gload[mask] = 0.0
        self.gcount[mask] = 0
        self.entered[mask] = -1
        pos, q = self._relative(f, side)
        self._weld(mask, f, side, pos, q, HD["SOFT"])
        self.settle_end = torch.where(mask, n + round(HD["SETTLE_S"] / H), self.settle_end)
        self.settle_start = torch.where(mask[:, None], pos, self.settle_start)

    def _clear(self, mask, robot):
        """The releasing robot's glove and hands soft in the worlds of mask (hands.Hands._clear for CLEAR_S)."""
        ids = torch.nonzero(mask).flatten()
        if len(ids) == 0:
            return
        g = self.clear_geoms[self.fielder_of[robot[ids]]]                           # (k, ngeom)
        self.solimp_t[ids] = torch.where(g[..., None], self.soft_imp, self.solimp0)
        self.solmix_t[ids] = torch.where(g, 1e9, self.solmix0)
        self.solref_t[ids] = torch.where(g[..., None], self.soft_ref, self.solref0)

    def _unclear(self, mask):
        ids = torch.nonzero(mask).flatten()
        if len(ids):
            self.solimp_t[ids] = self.solimp0
            self.solmix_t[ids] = self.solmix0
            self.solref_t[ids] = self.solref0

    def _let_go(self, mask, n, how: str, at=None):
        """hands.Hands.let_go in the worlds of mask: the holder's hand opens (how "open", at the instant `at`:
        physics steps, fractional), or the ball slips or the robot falls. Returns the robot that held it (N,)."""
        robot = self.holder.clone()
        f = self.fielder_of[robot.clamp_min(0)].clamp_min(0)
        self.eq_active[:, self.hold_eq.reshape(-1)] &= ~mask[:, None]
        self.holder = torch.where(mask, -1, self.holder)
        self.settle_end = torch.where(mask, -1, self.settle_end)
        self.rel_on &= ~mask
        ar = torch.arange(self.n_envs, device=self.dev)
        ex = self.excluded[ar, robot.clamp_min(0)]
        self.excluded[ar, robot.clamp_min(0)] = torch.where(mask, n + round(HD["EXCLUDE_S"] / H), ex)
        if at is not None:
            interp = mask & (self.last_n == n - 1) & (at > (n - 1).to(F64)) & (at < n.to(F64))
            if bool(interp.any()):
                fr = (at - (n - 1).to(F64))[:, None]
                dt = ((n.to(F64) - at) * H)[:, None]
                x = self.last_x + fr * (self._ball_xstate() - self.last_x)
                g = torch.tensor([0.0, 0.0, G], dtype=F64, device=self.dev)
                pos = x[:, :3] + dt * x[:, 3:6] + 0.5 * dt * dt * g
                v = torch.cat([x[:, 3:6] + dt * g, x[:, 6:9]], -1)
                im = interp[:, None]
                dtp = self.qpos.dtype
                self.qpos[:, self.ball_q[:3]] = torch.where(im, pos.to(dtp), self.qpos[:, self.ball_q[:3]])
                self.qvel[:, self.ball_v] = torch.where(im, v.to(dtp), self.qvel[:, self.ball_v])
        if how == "open":
            self._clear(mask, robot)
            self.clear_robot = torch.where(mask, robot, self.clear_robot)
            self.clear_until = torch.where(mask, n + round(HD["CLEAR_S"] / H), self.clear_until)
        R = self.released
        R["robot"] = torch.where(mask, robot, R["robot"])
        R["n"] = torch.where(mask, n, R["n"])
        R["v"] = torch.where(mask[:, None], self._ball_vel(), R["v"])
        del f
        return robot

    def _holds(self, gloves_touching):
        """hands.Hands.after_step for every world."""
        n = self.n_phys
        ar = torch.arange(self.n_envs, device=self.dev)
        # CLEAR_S over
        over = (self.clear_robot >= 0) & (n >= self.clear_until)
        if bool(over.any()):
            self._unclear(over)
            self.clear_robot = torch.where(over, -1, self.clear_robot)
        # a due release
        due = self.rel_on & (n.to(F64) >= self.rel_at)
        if bool(due.any()):
            go = due & (self.holder == self.rel_robot)
            at = self.rel_at.clone()
            self.rel_on &= ~due
            if bool(go.any()):
                who = self._let_go(go, n, "open", at=at)
                self.emit("release", go, who)
        self.last_n = n.clone()
        self.last_x = self._ball_xstate()
        # the settling hold
        held = self.holder >= 0
        st = held & (self.settle_end >= 0)
        if bool(st.any()):
            ids = torch.nonzero(st).flatten()
            f = self.fielder_of[self.holder[ids]]
            sd = self.hold_side[ids]
            e = self.hold_eq[f, sd]
            s = torch.clamp(1.0 - (self.settle_end[ids] - n[ids]).to(F64) * H / HD["SETTLE_S"], max=1.0)
            fj = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            start = self.settle_start[ids]
            hp = self.hold_pt[sd]
            dt = self.eq_data_t.dtype
            self.eq_data_t[ids, e, 3:6] = (start + (hp - start) * fj[:, None]).to(dt)
            self.eq_solref_t[ids, e, 0] = (HD["SOFT"] * (HD["HARD"] / HD["SOFT"]) ** fj).to(dt)
            self.settle_end[ids] = torch.where(n[ids] >= self.settle_end[ids], -1, self.settle_end[ids])
        # a held ball
        if bool(held.any()):
            rob = self.holder.clamp_min(0)
            f = self.fielder_of[rob].clamp_min(0)
            fell = held & self.fallen[ar, rob]
            if bool(fell.any()):
                who = self._let_go(fell, n, "fall")
                self.emit("drop", fell, who)
            free_of_settle = held & ~fell & (self.settle_end < 0)
            hand = free_of_settle & (self.hold_side == HAND)
            if bool(hand.any()):
                slip = hand & (self._finger_load(f) > HD["SLIP_N"])
                if bool(slip.any()):
                    who = self._let_go(slip, n, "slip")
                    self.emit("slip", slip, who)
            gl = free_of_settle & (self.hold_side == GLOVE)
            if bool(gl.any()):
                near = gl & self._palm_near(f)
                if bool(near.any()):
                    self._take(near, n, f, torch.full_like(f, HAND))
                    self.emit("transfer", near, self.def_robot[f])
                chk = gl & ~near
                load = torch.linalg.vector_norm(self._held_force(), dim=-1)
                self.gload = torch.where(chk[:, None], torch.cat([self.gload[:, 1:], load[:, None]], 1), self.gload)
                self.gcount = torch.where(chk, (self.gcount + 1).clamp(max=self.nW), self.gcount)
                spill = chk & (self.gcount >= self.nW) & (self.gload.sum(1) / self.nW > HD["SLIP_N"])
                if bool(spill.any()):
                    who = self._let_go(spill, n, "spill")
                    self.emit("slip", spill, who)
        # a free ball: caught?
        free = ~held
        if not bool(free.any()):
            return
        c = self.xpos[:, self.ball_body].to(F64)                      # (N, 3) as it is after the step
        v = self._ball_vel()
        ps = self.site_xpos[:, self.pocket].to(F64)                    # (N, 5, 3)
        dist = torch.linalg.vector_norm(ps - c[:, None], dim=-1)
        pb = torch.as_tensor(np.asarray(self.m.site_bodyid), device=self.dev)[self.pocket]   # (5,)
        rel = []
        for f in range(NF):
            _, lin = self._vel_at(pb[f].expand(self.n_envs), ps[:, f])
            rel.append(v - lin)
        rel = torch.stack(rel, 1)                                      # (N, 5, 3)
        speed = torch.linalg.vector_norm(rel, dim=-1)
        out = dist > HD["CAPTURE_R"]
        newin = ~out & (self.entered < 0)
        ent = torch.where(out, torch.full_like(self.entered, -1),
                          torch.where(newin, (speed <= HD["CATCH_MPS"]).to(torch.int8), self.entered))
        self.entered = torch.where(free[:, None], ent, self.entered)
        nz = self.site_xmat_t[:, self.pocket].to(F64).reshape(self.n_envs, NF, 3, 3)[..., 2]
        into = (speed <= HD["CATCH_MPS"]) & ((speed < HD["STILL_MPS"]) | (_dot(rel, nz) < 0.0))
        trapped = gloves_touching & (speed < HD["STILL_MPS"])
        skip = (self.excluded[:, self.def_robot] > n[:, None]) | self.fallen[:, self.def_robot] | (self.entered == 0)
        cand = free[:, None] & ~skip & (((dist <= HD["CAPTURE_R"]) & into) | trapped)
        if not bool(cand.any()):
            return
        dd = torch.where(cand, dist, torch.full_like(dist, 1e9))
        best = dd.argmin(1)
        got = cand.any(1)
        self._take(got, n, best, torch.full_like(best, GLOVE))
        self.emit("catch", got, self.def_robot[best])
        self.catch_speed = torch.where(got, torch.linalg.vector_norm(v, dim=-1),
                                       getattr(self, "catch_speed", torch.zeros_like(v[:, 0])))

    def _held_force(self):
        """hands.Hands._held_force: the force on the held ball now (N, 3)."""
        a = self.qacc_t[:, self.ball_v[:3]].to(F64)
        return B["MASS"] * (a - torch.tensor([0.0, 0.0, G], dtype=F64, device=self.dev))

    def _finger_load(self, f):
        """hands.Hands.finger_load: what the throwing hand's fingers bear (N,)."""
        ar = torch.arange(self.n_envs, device=self.dev)
        fr = self._held_force()
        nn = self.xmat_t[ar, self.wrist[f, HAND]].to(F64)[:, :, 1] * HD["PALM_N_RIGHT"]
        return torch.linalg.vector_norm(fr - torch.clamp(_dot(fr, nn), min=0.0)[:, None] * nn, dim=-1)

    def _palm_near(self, f):
        """hands.Hands._palm_near: the throwing palm's hold point within TRANSFER_R of the ball (N,)."""
        ar = torch.arange(self.n_envs, device=self.dev)
        b = self.wrist[f, HAND]
        at = self.xpos[ar, b].to(F64) + (self.xmat_t[ar, b].to(F64) @ self.hold_pt[HAND])
        return torch.linalg.vector_norm(at - self.xpos[ar, self.ball_body].to(F64), dim=-1) <= HD["TRANSFER_R"]

    def give(self, ids, robot: int = SL["PITCHER"], side: int = HAND):
        """hands.Hands.give: defence robot `robot` holds the ball at once in worlds ids (the referee's new ball: the
        pitcher's, in its throwing hand), moving with its hand."""
        ids = torch.as_tensor(ids, device=self.dev).long().reshape(-1)
        with wp.ScopedDevice(self.wp_device):
            mjw.kinematics(self.wm, self.wd)
            mjw.com_pos(self.wm, self.wd)
            mjw.com_vel(self.wm, self.wd)
        fi = int(self.fielder_of[robot])
        b = int(self.wrist[fi, side])
        Rw = self.xmat_t[ids, b].to(F64)
        r = Rw @ self.hold_pt[side]
        xb = self.xpos[ids, b].to(F64)
        cv = self.cvel_t[ids, b].to(F64)
        com = self.subtree_com_t[ids, int(self.body_root[b])].to(F64)
        ang, lin = cv[:, :3], cv[:, 3:] - torch.cross(xb - com, cv[:, :3], dim=-1)
        dt = self.qpos.dtype
        self.qpos[ids[:, None], self.ball_q[None, :3]] = (xb + r).to(dt)
        self.qpos[ids[:, None], self.ball_q[None, 3:]] = self.xquat[ids, b].to(dt)
        self.qvel[ids[:, None], self.ball_v[None, :3]] = (lin + torch.cross(ang, r, dim=-1)).to(dt)
        self.qvel[ids[:, None], self.ball_v[None, 3:]] = (Rw.transpose(-1, -2) @ ang[..., None])[..., 0].to(dt)
        mask = torch.zeros(self.n_envs, dtype=torch.bool, device=self.dev)
        mask[ids] = True
        f = torch.full((self.n_envs,), fi, dtype=torch.long, device=self.dev)
        sd = torch.full((self.n_envs,), side, dtype=torch.long, device=self.dev)
        q1 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=F64, device=self.dev).expand(self.n_envs, 4)
        self._weld(mask, f, sd, self.hold_pt[sd], q1, HD["HARD"])
        self.settle_end[ids] = -1
        self.last_n[ids] = -1

    def schedule_release(self, ids, robot, step, error=0.0):
        """hands.Hands.schedule_release: robot (an int or one per world) lets the ball go at physics step `step`
        (n_phys; an int or one per world) off by error x SIGMA_T (error: standard normal draws, or 0); if it does
        not hold it then, nothing happens."""
        ids = torch.as_tensor(ids, device=self.dev).long().reshape(-1)
        k = len(ids)
        st = torch.as_tensor(step, device=self.dev).to(F64).expand(k)
        er = torch.as_tensor(error, device=self.dev).to(F64).expand(k)
        self.rel_on[ids] = True
        self.rel_at[ids] = st + torch.round(er * HD["SIGMA_T"] / H * 1e9) / 1e9
        self.rel_robot[ids] = torch.as_tensor(robot, device=self.dev).long().expand(k)

    def _reset_holds(self, ids):
        ids = torch.as_tensor(ids, device=self.dev).long().reshape(-1)
        mask = torch.zeros(self.n_envs, dtype=torch.bool, device=self.dev)
        mask[ids] = True
        self.eq_active[ids[:, None], self.hold_eq.reshape(-1)[None]] = False
        self._unclear(mask)
        L = torch.long
        for name, val in (("holder", -1), ("settle_end", -1), ("clear_robot", -1), ("last_n", -1)):
            getattr(self, name)[ids] = val
        self.rel_on[ids] = False
        self.excluded[ids] = -1
        self.entered[ids] = -1
        self.gload[ids] = 0.0
        self.gcount[ids] = 0
        self.bat_last_ok[ids] = False
        self._pend[ids] = False
        self.released["robot"][ids] = -1
        self.released["n"][ids] = -1
        self.hit["n"][ids] = -1
        del L

    # ------------------------------------------------------------------ pitches in
    def launch(self, ids, p, v, w=None, at_step=None, robot: int = SL["PITCHER"]):
        """Balls of worlds ids let go of `robot`'s hand (the pitching machine's release: devworld.Machine) at p, v,
        spin w ((k, 3) or (3,), the field's frame, the spin in the world's frame): now, or at the beginning of control
        step at_step of those worlds (an int or one per world; tw.k counts each world's control steps). Any hold is
        let go; the robot's glove ignores the ball MACHINE_EXCLUDE_S."""
        ids = torch.as_tensor(ids, device=self.dev).long().reshape(-1)
        k = len(ids)
        tt = lambda x: torch.as_tensor(x, dtype=F64, device=self.dev).expand(k, 3)  # noqa: E731
        x = torch.cat([tt(p), tt(v), tt(0.0 if w is None else w)], -1)
        if at_step is not None:
            self._pend[ids] = True
            self._pend_k[ids] = torch.as_tensor(at_step, device=self.dev).long().expand(k)
            self._pend_x[ids] = x
            self._pend_robot[ids] = int(robot)
            return
        self._launch_now(ids, x, torch.full((k,), int(robot), device=self.dev, dtype=torch.long))

    def _launch_now(self, ids, x, robot):
        self._reset_holds(ids)
        FG.FieldTwin.put_ball(self, ids, x[:, :3], x[:, 3:6], x[:, 6:9])
        n = self.n_phys[ids]
        r = robot.clamp_min(0)
        self.excluded[ids, r] = torch.where(robot >= 0, n + round(MACHINE_EXCLUDE_S / H), self.excluded[ids, r])
        self.released["robot"][ids] = robot
        self.released["n"][ids] = n
        self.released["v"][ids] = x[:, 3:6]
        mask = torch.zeros(self.n_envs, dtype=torch.bool, device=self.dev)
        mask[ids] = True
        self.emit("release", mask, torch.full((self.n_envs,), -1, dtype=torch.long, device=self.dev).index_put(
            (ids,), robot))

    def put_ball(self, ids, pos, vel=(0.0, 0.0, 0.0), spin=(0.0, 0.0, 0.0)):
        """World.put_ball: the ball free (any hold let go)."""
        if getattr(self, "_ready", False) or hasattr(self, "holder"):
            self._reset_holds(ids)
        super().put_ball(ids, pos, vel, spin)

    # ------------------------------------------------------------------ hooks
    def _placed(self, ids):
        """After a placing: no hold, the bat in the batter's hands (the match's placing of a pitch)."""
        super()._placed(ids)
        self._reset_holds(ids)
        self.arm_bat(ids, SL["BATTER"])

    def _pre_physics(self):
        super()._pre_physics()
        if self._pend.any() and self.sub_i == 0:
            due = self._pend & (self._pend_k <= self.k)
            if bool(due.any()):
                ids = torch.nonzero(due).flatten()
                self._pend[ids] = False
                self._launch_now(ids, self._pend_x[ids], self._pend_robot[ids])
        v = self._ball_vel()
        f, tau = aero(v, self.ball_spin_world())
        ground = self.qpos[:, self.ball_q[2]].to(F64) <= B["RADIUS"] + W_["GROUND_TOL"]
        if B["GRASS_K"]:
            f = f - torch.where(ground[:, None], B["MASS"] * B["GRASS_K"] * v * torch.tensor([1.0, 1.0, 0.0], dtype=F64,
                                                                                               device=self.dev), 0.0)
        free = (self.holder < 0)[:, None]
        x = torch.cat([f, tau], -1)
        self.xfrc_applied[:, self.ball_body] = torch.where(free, x, 0.0).to(self.xfrc_applied.dtype)

    def _post_physics(self):
        super()._post_physics()
        self._off_the_bat()
        con = self._contacts()
        for name in ("ground", "fence", "net"):
            if bool(con[name].any()):
                self.emit("ball_" + name, con[name])
        rob = con["robot"]
        if bool(rob.any()):
            for i in torch.nonzero(rob.any(0)).flatten().tolist():
                self.emit("ball_robot", rob[:, i], torch.full_like(self.n_phys, i))
        self._holds(con["glove"])

    def _post_control(self):
        """World._falls: a robot that fell holding the bat drops it (the ball: the holds, next physics step)."""
        super()._post_control()
        fell = self.ev[:, FG.EV["fall"]]
        bit = self.bit[self.bat_slot.clamp_min(0)]
        drop = fell & (self.bat_slot >= 0) & ((self.ev_who[:, FG.EV["fall"]] & bit) != 0)
        if bool(drop.any()):
            self.drop_bat(torch.nonzero(drop).flatten())

    def info(self) -> dict:
        out = super().info()
        out["ball"] = {"numbers": "seat/ball_numbers.json", "physics_dt": H, "soft_impedance_during_clear": SOFT_IMP}
        return out


class BallTwin(BallMixin, FG.FieldTwin):
    """FieldTwin with the match's ball, bat and holds (module docstring)."""


class FullTwin(UG.UmpireMixin, BallMixin, FG.FieldTwin):
    """The match's field with its ball and its umpire: FieldTwin, the ball's physics (BallMixin) and the referee's
    calls as events (umpire_gpu.UmpireMixin, first: it reads the ball's holder and bat_slot)."""


# ---------------------------------------------------------------------------------------------- pitches
class PitchSampler:
    """Incoming pitches in the field's frame: release states (p, v, w) from the pitcher's hand, aimed to cross the
    plate's middle plane at points drawn in the ranges given (module docstring)."""

    def __init__(self, device="cpu", seed: int = 0):
        self.dev = torch.device(device)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))

    def _u(self, n, lo_hi):
        lo, hi = (float(lo_hi), float(lo_hi)) if isinstance(lo_hi, (int, float)) else map(float, lo_hi)
        return lo + (hi - lo) * torch.rand(n, generator=self.gen, device=self.dev, dtype=F64)

    def release_points(self, n, pelvis_r=0.0, release=None):
        """The release points: the pitcher's pelvis at field.MOUND (pelvis_r: a disc of that radius round it, kept
        within referee.RUBBER_M of the rubber's middle), the hand at devworld.RELEASE from it (release: (fwd, left,
        up), each a value or (lo, hi))."""
        mx, my, yaw = FD["MOUND"]
        rmid = FD["PITCH"] + FD["RUBBER"][1] / 2
        rel = MC["RELEASE"] if release is None else release
        ang = self._u(n, (0.0, 2 * math.pi))
        rad = pelvis_r * torch.sqrt(self._u(n, (0.0, 1.0)))
        px, py = mx + rad * torch.cos(ang), my + rad * torch.sin(ang)
        far = torch.hypot(px - rmid, py) > RL["RUBBER_M"]
        px, py = torch.where(far, torch.full_like(px, mx), px), torch.where(far, torch.full_like(py, my), py)
        fwd, left, up = (self._u(n, r) for r in rel)
        c, s = math.cos(yaw), math.sin(yaw)
        return torch.stack([px + fwd * c - left * s, py + fwd * s + left * c, up], -1)

    def aim(self, p, speed, y, z, w=None, iters: int = 12):
        """Velocities of `speed` from p whose flight (the twin's: to_plane, spin w) crosses x = ZONE_X at (y, z):
        devworld.aim's Newton steps on elevation and heading, batched. Returns v (N, 3) and the miss (m)."""
        d = torch.stack([FD["ZONE_X"] - p[:, 0], y - p[:, 1], z - p[:, 2]], -1)
        flat = torch.hypot(d[:, 0], d[:, 1])
        el, az = torch.atan2(d[:, 2], flat), torch.atan2(d[:, 1], d[:, 0])
        for _ in range(6):
            t = flat / (speed * torch.cos(el))
            el = torch.atan2(d[:, 2] + 0.5 * 9.81 * t * t, flat)

        def vel(e, a):
            return speed[:, None] * torch.stack([torch.cos(e) * torch.cos(a), torch.cos(e) * torch.sin(a), torch.sin(e)], -1)

        def miss(e, a):
            o = to_plane(p, vel(e, a), w)
            return torch.stack([o["cross"][:, 1] - y, o["cross"][:, 2] - z], -1), o["ok"]
        hh = 1e-4
        for _ in range(iters):
            f, _ = miss(el, az)
            fe, _ = miss(el + hh, az)
            fa, _ = miss(el, az + hh)
            J = torch.stack([(fe - f) / hh, (fa - f) / hh], -1)
            det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
            okd = det.abs() > 1e-12
            ds = torch.where(okd, det, torch.ones_like(det))
            de = (-J[:, 1, 1] * f[:, 0] + J[:, 0, 1] * f[:, 1]) / ds
            da = (J[:, 1, 0] * f[:, 0] - J[:, 0, 0] * f[:, 1]) / ds
            el = el + torch.where(okd, de.clamp(-0.2, 0.2), torch.zeros_like(de))
            az = az + torch.where(okd, da.clamp(-0.2, 0.2), torch.zeros_like(da))
        f, ok = miss(el, az)
        return vel(el, az), torch.where(ok, torch.linalg.vector_norm(f, dim=-1), torch.full_like(f[:, 0], 9.0))

    def pitches(self, n: int, speed=None, y=None, z=None, spin=(0.0, 0.0), pelvis_r: float = 0.0, release=None,
                scatter_deg: float = 0.0, max_miss: float = 0.005) -> dict:
        """n pitches: speed (m/s), the crossing point y, z at x = ZONE_X (m), each a value or (lo, hi) (defaults: the
        pitching machine's bounds, devworld.BOUNDS), spin magnitude (rad/s, (lo, hi), a random axis), the release
        point (release_points), the direction's scatter (degrees, the sigma of elevation and heading: the machine's
        `scatter`, applied after the aim). Released towards home faster than referee.SLIP_MPS (a pitch, not a slip).
        Returns p, v, w (n, 3) float32, target (n, 2), cross (n, 3) where it crosses, t (s), strike (the crossing
        touches the zone: field.in_zone), ground (it touched the ground before the plate)."""
        bd = MC["bounds"]
        speed = bd["speed"] if speed is None else speed
        y = bd["y"] if y is None else y
        z = bd["z"] if z is None else z
        p = self.release_points(n, pelvis_r, release)
        sp, ty, tz = self._u(n, speed), self._u(n, y), self._u(n, z)
        mag = self._u(n, spin)
        ax = torch.randn(n, 3, generator=self.gen, device=self.dev, dtype=F64)
        w = ax / torch.linalg.vector_norm(ax, dim=-1, keepdim=True).clamp_min(1e-12) * mag[:, None]
        v, m = self.aim(p, sp, ty, tz, w)
        if scatter_deg:
            e = torch.randn(n, 2, generator=self.gen, device=self.dev, dtype=F64) * math.radians(scatter_deg)
            el = torch.asin((v[:, 2] / sp).clamp(-1, 1)) + e[:, 0]
            az = torch.atan2(v[:, 1], v[:, 0]) + e[:, 1]
            v = sp[:, None] * torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)], -1)
        o = to_plane(p, v, w)
        keep = o["ok"] & (-v[:, 0] >= RL["SLIP_MPS"]) & ((m <= max_miss) | bool(scatter_deg))
        return {"p": p.float(), "v": v.float(), "w": w.float(), "target": torch.stack([ty, tz], -1).float(),
                "cross": o["cross"].float(), "t": o["t"].float(), "ground": o["ground"],
                "strike": in_zone(o["cross"][:, 1], o["cross"][:, 2]) & o["ok"], "keep": keep}

    def _keep(self, n, draw, max_rounds: int = 30):
        out, got = [], 0
        for _ in range(max_rounds):
            d = draw(max(2 * n, 256))
            ok = d.pop("keep")
            if ok.any():
                out.append({k: x[ok] for k, x in d.items()})
                got += int(ok.sum())
            if got >= n:
                break
        if got < n:
            raise RuntimeError(f"PitchSampler: only {got} of {n} pitches in {max_rounds} rounds; widen the ranges")
        return {k: torch.cat([o[k] for o in out])[:n] for k in out[0]}

    def strikes(self, n: int, **kw) -> dict:
        """n pitches crossing the zone (field.in_zone at the plate's middle plane), in the air to the plate."""
        kw.setdefault("y", (-FD["ZONE_HALF"], FD["ZONE_HALF"]))
        kw.setdefault("z", (FD["ZONE_LO"], FD["ZONE_HI"]))

        def draw(B_):
            d = self.pitches(B_, **kw)
            d["keep"] = d["keep"] & d["strike"] & ~d["ground"]
            return d
        return self._keep(n, draw)

    def balls(self, n: int, **kw) -> dict:
        """n pitches crossing the plate's middle plane outside the zone (or touching the ground first), within the
        crossing ranges given (default the machine's bounds)."""
        def draw(B_):
            d = self.pitches(B_, **kw)
            d["keep"] = d["keep"] & (~d["strike"] | d["ground"])
            return d
        return self._keep(n, draw)

    def sample(self, n: int, strike_share: float, **kw) -> dict:
        """n pitches, the share strike_share of them strikes(), the rest balls() (kind: 1 strike, 0 ball); kw: strike={...},
        ball={...} their arguments."""
        ns = int(round(n * strike_share))
        parts = []
        if ns:
            s = self.strikes(ns, **kw.get("strike", {}))
            s["kind"] = torch.ones(ns, device=self.dev)
            parts.append(s)
        if n - ns:
            b = self.balls(n - ns, **kw.get("ball", {}))
            b["kind"] = torch.zeros(n - ns, device=self.dev)
            parts.append(b)
        out = {k: torch.cat([q[k] for q in parts]) for k in parts[0]}
        j = torch.randperm(n, generator=self.gen, device=self.dev)
        return {k: x[j] for k, x in out.items()}

    @staticmethod
    def from_arrays(p, v, w=None, device="cpu") -> dict:
        """Your own release states (e.g. pitches seen in the practice world), as a bank."""
        P = torch.as_tensor(np.asarray(p, float), dtype=F64, device=device)
        V = torch.as_tensor(np.asarray(v, float), dtype=F64, device=device)
        Wv = torch.zeros_like(P) if w is None else torch.as_tensor(np.asarray(w, float), dtype=F64, device=device)
        o = to_plane(P, V, Wv)
        return {"p": P.float(), "v": V.float(), "w": Wv.float(), "cross": o["cross"].float(), "t": o["t"].float(),
                "ground": o["ground"], "strike": in_zone(o["cross"][:, 1], o["cross"][:, 2]) & o["ok"]}


__all__ = ["FullTwin", "BallTwin", "BallMixin", "PitchSampler", "aero", "c_lift", "ball_step", "to_plane", "in_zone", "bat_radius",
           "cor", "swept_touch", "impulse", "collision_matrix", "quat_mat", "GLOVE", "HAND", "NUM", "FG"]
