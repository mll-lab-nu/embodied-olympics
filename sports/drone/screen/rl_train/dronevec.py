"""Vectorised (torch, CPU or GPU) copy of the drone sport's match world for RL training (sports/drone/race.py).

Physics mirrored from race.Craft / race.Race.step, line for line:
  per control step (10 ms): the gust update (first-order filtered noise), then 5 physics substeps of 2 ms, each:
  the Betaflight-like rate loop (race.Craft._rate_loop) -> duties; the rotors / drag / battery (race.Craft._forces)
  with the world force and torque held over the substep; MuJoCo's RK4 of the free rigid body (mj_RungeKutta:
  stages from X0, the free joint's quaternion integrated in the local frame by the angular velocity, the final
  update with the B-weighted velocities and accelerations); then the referee: contacts (here: a sphere of the
  drone's collision radius against every box of the scene) and the next gate's crossing (race.Gate.crossed).
The command protocol is the training's peer protocol: a decision every D = 3 control steps from the state at step k,
in force from step k + 3 (the match's former reaction delay D = 3, removed in core 0.5.0; the policy was trained so) (an acro command with a duration; afterwards rates 0, throttle kept).

Equivalence with race.Race (open-loop, the same acro commands and gusts): equiv.py.
"""
from __future__ import annotations

import math

import numpy as np
import torch

import race as R

G = R.G
DT = R.DT
SUB = R.SUBSTEPS
H = DT / SUB
V = R.VEHICLE
FCD = R.FC
D_STEPS = 3                      # the training's decision period = its effect delay (control steps)
CMD_DURATION = 0.05              # s: each decision's acro command holds 5 control steps
DRONE_R = V["collision_radius_m"]   # 0.19 m: prop tip from the centre (the training collision sphere)
NGMAX = 10


def ocv_np(soc):
    return V["battery"]["cells"] * np.interp(soc, R.SOC_T, R.OCV_T)


class Consts:
    def __init__(self, dev, dt):
        t = lambda x: torch.as_tensor(np.asarray(x, float), dtype=dt, device=dev)   # noqa: E731
        self.J = t(R.J)
        self.ROTOR_R = t(R.ROTOR_R)
        self.SPIN = t(R.SPIN)
        self.ALLOC = t(R.ALLOC)
        self.ALLOC_PINV = t(R.ALLOC_PINV)
        self.KP = t(FCD["rate_kp_per_s"])
        self.KI = t(FCD["rate_ki_per_s2"])
        self.RATE_MAX = t(R.RATE_MAX)
        self.DRAG_AREA = t(V["body_drag_area_m2"])
        self.SOC_T = t(R.SOC_T)
        self.OCV_T = t(R.OCV_T)
        self.GVEC = t([0.0, 0.0, -G])
        self.EZ = t([0.0, 0.0, 1.0])


def interp1(x, xp, fp):
    """np.interp for a 1-D table (x: any shape)."""
    x = x.clamp(xp[0], xp[-1])
    i = torch.searchsorted(xp, x.contiguous(), right=True).clamp(1, len(xp) - 1)
    x0, x1, f0, f1 = xp[i - 1], xp[i], fp[i - 1], fp[i]
    return f0 + (f1 - f0) * (x - x0) / (x1 - x0)


def quat_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def quat_mul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def quat_integrate(q, w, h):
    """mju_quatIntegrate: q * exp(w h / 2) (w in the local frame), normalised."""
    ang = torch.linalg.norm(w, dim=-1, keepdim=True)
    axis = w / ang.clamp_min(1e-300 if w.dtype == torch.float64 else 1e-30)
    half = 0.5 * ang * h
    qr = torch.cat([torch.cos(half), axis * torch.sin(half)], -1)
    out = quat_mul(q, qr)
    return out / torch.linalg.norm(out, dim=-1, keepdim=True)


def max_thrust(v_term):
    return R.K_F * (V["rotor_speed_max_rad_s"] * v_term / V["v_ref_V"]) ** 2


def wind_of(p, a, gust, t):
    return a[:, None] * torch.stack([
        0.55 * torch.sin(0.31 * t + p[:, 0]) + 0.25 * torch.cos(0.83 * t + p[:, 1]),
        0.55 * torch.sin(0.43 * t + p[:, 1]) + 0.25 * torch.cos(0.91 * t + p[:, 2]),
        0.10 * torch.sin(0.6 * t + p[:, 2])], -1) + gust


class Physics:
    """N drones' state and the physics of race.Craft (no referee)."""

    def __init__(self, n, dev="cpu", dt=torch.float32):
        self.n, self.dev, self.dt = n, dev, dt
        self.c = Consts(dev, dt)
        z = lambda *s: torch.zeros(n, *s, dtype=dt, device=dev)   # noqa: E731
        self.pos, self.vel, self.w = z(3), z(3), z(3)
        self.quat = z(4)
        self.quat[:, 0] = 1
        self.omega, self.duty, self.thrust = z(4), z(4), z(4)
        self.rate_i = z(3)
        self.soc, self.v_term, self.current = z(), z(), z()
        self.t = z()
        self.gust = z(3)
        self.wind_phase = z(3)
        self.wind_amp = z()
        self.gust_sigma = z()

    def init_hover(self, idx, soc=None):
        """race.Craft.__init__ for the drones idx (pos, vel, quat set by the caller)."""
        k = len(idx) if not isinstance(idx, slice) else self.n
        soc_v = torch.full((k,), V["battery"]["soc_start"], dtype=self.dt, device=self.dev) if soc is None else soc
        self.soc[idx] = soc_v
        vt = V["battery"]["cells"] * interp1(soc_v, self.c.SOC_T, self.c.OCV_T)
        self.v_term[idx] = vt
        self.current[idx] = 0.0
        self.omega[idx] = R.W_HOVER
        self.thrust[idx] = R.HOVER_THRUST
        self.rate_i[idx] = 0.0
        mt = R.K_F * (V["rotor_speed_max_rad_s"] * vt / V["v_ref_V"]) ** 2
        self.duty[idx] = torch.sqrt(R.HOVER_THRUST / mt)[:, None].expand(-1, 4)
        self.gust[idx] = 0.0

    def max_thrust_now(self):
        return max_thrust(self.v_term)

    def wind(self, t):
        return wind_of(self.wind_phase, self.wind_amp, self.gust, t)

    def state(self):
        return {k: getattr(self, k) for k in STATE_KEYS}

    def set_state(self, st):
        for k in STATE_KEYS:
            setattr(self, k, st[k])


    def update_gust(self, noise=None):
        """race.Race._update_gust (noise: (n, 3) standard normals; drawn here when None)."""
        a = math.exp(-DT / 1.2)
        if noise is None:
            noise = torch.randn(self.n, 3, dtype=self.dt, device=self.dev)
        sig = self.gust_sigma[:, None] * torch.tensor([1.0, 1.0, 0.4], dtype=self.dt, device=self.dev)
        on = (self.gust_sigma > 0)[:, None]
        self.gust = torch.where(on, a * self.gust + sig * math.sqrt(1 - a * a) * noise, self.gust)

    def rate_loop(self, throttle, rates):
        c, w = self.c, self.w
        err = rates - w
        self.rate_i = (self.rate_i + err * H).clamp(-FCD["rate_i_limit"], FCD["rate_i_limit"])
        alpha = c.KP * err + c.KI * self.rate_i
        torque = c.J * alpha + torch.cross(w, c.J * w, dim=-1)
        du = (torque @ c.ALLOC_PINV.T) / (2 * max_thrust(self.v_term) * throttle.clamp_min(FCD["tpa_floor"]))[:, None]
        lo, hi = FCD["idle_duty"], 1.0
        span = du.max(-1).values - du.min(-1).values
        du = torch.where((span > hi - lo)[:, None], du * ((hi - lo) / span.clamp_min(1e-12))[:, None], du)
        u = throttle[:, None] + du
        mx = u.max(-1, keepdim=True).values
        u = torch.where(mx > hi, u - (mx - hi), u)
        mn = u.min(-1, keepdim=True).values
        u = torch.where(mn < lo, u + (lo - mn), u)
        self.duty = u.clamp(lo, hi)

    def forces(self):
        """race.Craft._forces: (world force, world torque) for this substep; updates rotors and battery."""
        c = self.c
        Rm = quat_mat(self.quat)
        v_air_b = torch.einsum("nji,nj->ni", Rm, self.vel - wind_of(self.wind_phase, self.wind_amp, self.gust, self.t))
        w_body = self.w
        w_ss = self.duty * (V["rotor_speed_max_rad_s"] * self.v_term / V["v_ref_V"])[:, None]
        omega_new = self.omega + (w_ss - self.omega) * (1 - math.exp(-H / V["motor_tau_s"]))
        w_dot = (omega_new - self.omega) / H
        self.omega = omega_new
        cr_z = w_body[:, 0:1] * c.ROTOR_R[:, 1] - w_body[:, 1:2] * c.ROTOR_R[:, 0]     # cross(w, r)[:, 2]
        v_in = v_air_b[:, 2:3] + cr_z
        v_pitch = V["prop_pitch_m"] * self.omega / (2 * math.pi)
        inflow = (1.0 - v_in / v_pitch.clamp_min(1e-3)).clamp(0.0, 1.25)
        z_rotor = self.pos[:, 2:3] + torch.einsum("nij,kj->nki", Rm, c.ROTOR_R)[:, :, 2]
        ratio = V["prop_radius_m"] / (4 * z_rotor.clamp_min(V["prop_radius_m"] / 2))
        self.thrust = R.K_F * self.omega ** 2 * inflow / (1.0 - ratio ** 2)
        drag = V["rotor_drag_per_kg_s"]
        fx = -R.M * drag[0] / (4 * R.W_HOVER) * self.omega.sum(-1, keepdim=True) * v_air_b[:, :2]
        fz = self.thrust.sum(-1) - R.M * drag[2] * v_air_b[:, 2]
        f_b = torch.cat([fx, fz[:, None]], -1) - 0.5 * R.RHO * c.DRAG_AREA * v_air_b.abs() * v_air_b
        tq = self.thrust @ c.ALLOC.T
        Ir = V["rotor_inertia_kg_m2"]
        tq = tq - torch.stack([torch.zeros_like(fz), torch.zeros_like(fz), Ir * (w_dot @ c.SPIN)], -1)
        tq = tq - Ir * (self.omega @ c.SPIN)[:, None] * torch.cross(w_body, c.EZ.expand_as(w_body), dim=-1)
        b = V["battery"]
        power = (self.thrust.clamp_min(0) ** 1.5).sum(-1) / (V["figure_of_merit"] * math.sqrt(2 * R.RHO * R.AREA)) \
            / V["motor_efficiency"]
        voc = b["cells"] * interp1(self.soc, c.SOC_T, c.OCV_T)
        disc = voc * voc - 4 * b["internal_resistance_ohm"] * power
        self.v_term = 0.5 * (voc + torch.sqrt(torch.maximum(disc, 0.25 * voc * voc)))
        self.current = power / self.v_term + b["avionics_A"]
        self.soc = (self.soc - self.current * H / (3600 * b["capacity_Ah"])).clamp_min(0.0)
        F = torch.einsum("nij,nj->ni", Rm, f_b)
        T = torch.einsum("nij,nj->ni", Rm, tq)
        return F, T

    def _acc(self, q, w, F, T):
        Rm = quat_mat(q)
        J = self.c.J
        tq_b = torch.einsum("nji,nj->ni", Rm, T)
        alpha = (tq_b - torch.cross(w, J * w, dim=-1)) / J
        return F / R.M + self.c.GVEC, alpha

    def rk4(self, F, T):
        """MuJoCo mj_RungeKutta (4 stages) of the free body with constant applied world force / torque."""
        p0, q0, v0, w0 = self.pos, self.quat, self.vel, self.w
        a0, al0 = Physics._acc(self, q0, w0, F, T)
        p1 = p0 + 0.5 * H * v0
        q1 = quat_integrate(q0, 0.5 * w0, H)
        v1, w1 = v0 + 0.5 * H * a0, w0 + 0.5 * H * al0
        a1, al1 = Physics._acc(self, q1, w1, F, T)
        q2 = quat_integrate(q0, 0.5 * w1, H)
        v2, w2 = v0 + 0.5 * H * a1, w0 + 0.5 * H * al1
        a2, al2 = Physics._acc(self, q2, w2, F, T)
        q3 = quat_integrate(q0, w2, H)
        v3, w3 = v0 + H * a2, w0 + H * al2
        a3, al3 = Physics._acc(self, q3, w3, F, T)
        vb = (v0 + 2 * v1 + 2 * v2 + v3) / 6
        wb = (w0 + 2 * w1 + 2 * w2 + w3) / 6
        ab = (a0 + 2 * a1 + 2 * a2 + a3) / 6
        alb = (al0 + 2 * al1 + 2 * al2 + al3) / 6
        self.pos = p0 + H * vb
        self.quat = quat_integrate(q0, wb, H)
        self.vel = v0 + H * ab
        self.w = w0 + H * alb
        del p1

    def substep(self, throttle, rates):
        self.set_state(phys_substep(self.state(), throttle, rates, self.c))


# ------------------------------------------------------------------------------------- functional form (torch.compile)
STATE_KEYS = ("pos", "quat", "vel", "w", "omega", "duty", "thrust", "rate_i", "soc", "v_term", "current", "t",
              "gust", "wind_phase", "wind_amp")


class _S:
    """A plain holder so the Physics methods run on a state dict (traced by torch.compile)."""
    pass


def phys_substep(st, thr, rates, c):
    p = _S()
    for k in STATE_KEYS:
        setattr(p, k, st[k])
    p.c = c
    Physics.rate_loop(p, thr, rates)
    F, T = Physics.forces(p)
    Physics.rk4(p, F, T)
    p.t = p.t + H
    return {k: getattr(p, k) for k in STATE_KEYS}


# ===================================================================================================== the course
def course_entry(seed, level):
    gates = R.course(int(seed), int(level))
    panels = R.panels_for(gates, int(seed), int(level))
    lateral = R.slot_offsets(2)
    back = R.start_back(gates, lateral)
    return gates, panels, back


def make_bank(seeds_levels, path_pts=768):
    """Course bank (numpy): gates, panels, shutters' gates, start line, and the other drone's paths (one per slot:
    straight from the slot to gate 1, then three laps of the closed spline through the gate centres)."""
    B = len(seeds_levels)
    gc = np.zeros((B, NGMAX, 3))
    gy = np.zeros((B, NGMAX))
    ng = np.zeros(B, np.int64)
    lv = np.zeros(B, np.int64)
    pc = np.zeros((B, 2, 3))
    py = np.zeros((B, 2))
    pv = np.zeros((B, 2))
    sh_gate = np.zeros((B, 4), np.int64)
    sh_v = np.zeros((B, 4))
    back = np.zeros(B)
    path = np.zeros((B, 2, path_pts, 3))
    path_ds = np.zeros((B, 2))
    lat = R.slot_offsets(2)
    for b, (seed, level) in enumerate(seeds_levels):
        gates, panels, bk = course_entry(seed, level)
        n = len(gates)
        ng[b], lv[b], back[b] = n, level, bk
        for i, g in enumerate(gates):
            gc[b, i], gy[b, i] = g.center, g.yaw
        for i, p in enumerate(panels):
            pc[b, i], py[b, i], pv[b, i] = p.center, p.yaw, 1
        for i, k in enumerate(R.SHUTTERS[level]["gates"]):
            sh_gate[b, i], sh_v[b, i] = k - 1, 1
        sp = R.closed_spline([g.center for g in gates], per_m=4.0)
        # rotate so the spline starts at gate 1 (closed_spline starts at P[0] = gate 1's centre)
        lap = np.vstack([sp, sp[:1]])
        g1 = gates[0]
        side = np.array([-math.sin(g1.yaw), math.cos(g1.yaw), 0.0])
        for s in range(2):
            st = g1.center - bk * g1.normal + lat[s] * side
            pre = np.linspace(st, g1.center, 20)
            poly = np.vstack([pre[:-1], lap, lap[1:], lap[1:]])
            seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
            cum = np.r_[0, np.cumsum(seg)]
            u = np.linspace(0, cum[-1], path_pts)
            path[b, s] = np.stack([np.interp(u, cum, poly[:, k]) for k in range(3)], -1)
            path_ds[b, s] = cum[-1] / (path_pts - 1)
    return dict(gc=gc, gy=gy, ng=ng, lv=lv, pc=pc, py=py, pv=pv, sh_gate=sh_gate, sh_v=sh_v, back=back,
                path=path, path_ds=path_ds)


def gate_boxes():
    """Every collidable box of one gate in its local frame (x along its normal): (centre (3), half sizes (3)) for the
    4 frame bars, the tag plate and the 2 stands (the stands' z extent depends on the gate's height: handled by the
    caller through the floor-to-frame span)."""
    w = h = R.OPENING
    B = R.BORDER
    out = [((0, -w / 2 - B / 2, 0), (B / 2, B / 2, h / 2 + B)),
           ((0, w / 2 + B / 2, 0), (B / 2, B / 2, h / 2 + B)),
           ((0, 0, h / 2 + B / 2), (B / 2, w / 2, B / 2)),
           ((0, 0, -h / 2 - B / 2), (B / 2, w / 2, B / 2)),
           ((-0.057, 0, h / 2 + B + R.TAG_OFFSET), (0.012, 0.52, 0.07))]
    return np.array(out, float)
