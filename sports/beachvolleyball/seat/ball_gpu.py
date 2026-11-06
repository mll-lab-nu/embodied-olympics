"""ball_gpu: the match's ball on the GPU, one per world of the court twin (seat/court_gpu.py CourtTwin: four G1s, the
net and the sand in one world). The match's ball is not a MuJoCo body (world.py: a mocap body shows it); it flies and
meets things in Python between the physics steps. This module is that Python, batched over the worlds in torch, every
number read from seat/ball_twin.json (seat/make_ball.py writes it from the match's own files: court.py, world.py,
impact.py, aero.py, sport.toml [spec]).

What runs as in the match (world.py World.ball_step, ball_substep, carry, contact; court.py; impact.py), after every
2 ms physics step of the robots (CourtTwin calls after_physics), in BALL_SUB = 2 ball steps of 1 ms:
  * the flight: a point of mass m under gravity and the drag 0.5 rho cd (pi d^2 / 4) |u| u on its velocity relative to
    the world's wind u = v - wind, a semi-implicit Euler step (court.Ball.fly);
  * the robots, in the match's order (robot 0's palms, left then right, then its body parts in geom order, then robot
    1's, ...), each robot only while its pelvis is within NEAR of the ball: a palm is a box (impact.sphere_box); a body
    part (World.parts: every collision geom of the robot but the palms and the hands' links) is met where the ball's
    sphere overlaps the part's shape (meshes: MuJoCo's convex hull of the mesh, the exact distance to its triangles,
    as mj_geomDistance; spheres, cylinders and boxes exactly);
  * a contact (World.contact): the robot's effective mass along the normal at the contact point, m_eff = 1 / (n' J
    M^-1 J' n) over the robot's own 35 degrees of freedom (J from MuJoCo Warp's cdof, M its mass matrix with the
    armature), a joint within STOP_TOL of a range limit that the reaction pushes further in locked (round by round, as
    impact.effective_mass); the surface point's velocity from MuJoCo Warp's cvel; the frictionless impulse law
    (impact.bounce: restitution e_hand on the palms, e_body elsewhere); the robot gets the opposite impulse (qvel -=
    P M^-1 J' n); the ball is pushed out of the overlap;
  * the net: a fixed 1 m deep sheet (court.net_contact, restitution e_net), the antennae (court.antenna_touch), the
    net's plane crossed (court.crossing: over it inside the crossing space or not, or wholly under the net) and the
    sand (court.landed);
  * before the service the ball rests on the server's left palm (World.carry: it follows the palm while the palm
    faces up within atan(GRIP) and pushes it; lifted off, it flies and lands back, or has left the palm LIFT above
    it: the toss).
The events go into the twin's StepEvents (CourtTwin.ev, its docstring): toss; per robot its first contact in a ball
step (touch, its part, the geom's centre, the ball's vx after, the highest point since the contact before); cross,
under, antenna, land. Where the ball lands it stops (the match's rally ends there): live turns False.

What is not the match: float32 for the robots and the ball (MuJoCo Warp; the match float64 on MuJoCo 3.3.7), so single
contacts near a shape's edge can come out differently; parity: seat/ball_parity.py.

State (N worlds): p, v (N, 3), top, top_before (N,), held (N,) the robot whose palm carries it (-1: free), live (N,),
wind (N, 3). launch / hold / clear / set_wind act at once; snapshot / restore / mirror_snapshot / advance move a ball
between worlds (CourtTwin's cross-world transfer).
"""
from __future__ import annotations

import json
import math
import os
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
NUMBERS = next((p for p in (os.path.join(d, "ball_twin.json") for d in (HERE, os.path.dirname(HERE)))
                if os.path.isfile(p)), os.path.join(HERE, "ball_twin.json"))    # a checkout: seat/; the seat: /opt/ro
PALM, BODY = 0, 1                                     # touch_part
PARKED = (0.0, 0.0, -5.0)                             # where the match keeps a ball out of play


def numbers(path: str = NUMBERS) -> SimpleNamespace:
    """The match's numbers (seat/ball_twin.json) as one namespace, with the drag coefficient per unit mass."""
    with open(path) as f:
        J = json.load(f)
    b, s, c = J["ball"], J["steps"], J["court"]
    k = 0.5 * b["rho"] * b["cd"] * math.pi * b["diameter"] ** 2 / 4       # aero.Ball.load: force = -k |u| u
    return SimpleNamespace(raw=J, r=b["r"], m=b["m"], k_drag=k, e_hand=b["e_hand"], e_body=b["e_body"],
                           e_net=b["e_net"], dt=s["ball_dt"], h=s["physics_dt"], sub=s["ball_sub"],
                           control_dt=s["control_dt"], g=c["g"], half_l=c["half_l"], half_w=c["half_w"],
                           net_top=c["net_top"], net_depth=c["net_depth"], net_half=c["net_half"], net_t=c["net_t"],
                           antenna_y=c["antenna_y"], antenna_top=c["antenna_top"], antenna_r=c["antenna_r"],
                           near=J["contact"]["near"], eps=J["contact"]["eps"], stop_tol=J["contact"]["stop_tol"],
                           cos_grip=J["carry"]["cos_grip"], lift=J["carry"]["lift"],
                           serve_palm=J["carry"]["serve_palm"], wind_max=J["wind"]["max_m_s"])


C = numbers()


# ---------------------------------------------------------------------------------------------- physics on tensors
def fly(p, v, wind, c: SimpleNamespace = C, dt: float | None = None):
    """court.Ball.fly on tensors (..., 3): one step of gravity and drag in the wind; (p, v) after."""
    dt = c.dt if dt is None else dt
    u = v - wind
    a = -(c.k_drag / c.m) * torch.linalg.vector_norm(u, dim=-1, keepdim=True) * u
    a = a + torch.tensor([0.0, 0.0, c.g], dtype=v.dtype, device=v.device)
    v1 = v + a * dt
    return p + v1 * dt, v1


def advance(p, v, n, wind, c: SimpleNamespace = C):
    """States (K, 3) flown n ball steps on (an int or one per state) in their wind (K, 3) or one wind: the flight
    alone (nothing stops them; check the net and the sand yourself, e.g. ball_shots.flight)."""
    n = torch.as_tensor(n, device=p.device).long().expand(p.shape[0])
    w = torch.as_tensor(wind, dtype=p.dtype, device=p.device).expand_as(p)
    for i in range(int(n.max().item()) if len(n) else 0):
        p1, v1 = fly(p, v, w, c)
        go = (i < n)[:, None]
        p, v = torch.where(go, p1, p), torch.where(go, v1, v)
    return p, v


def bounce(v, n, v_s, e, m: float, m_eff):
    """impact.bounce on tensors: (the ball's velocity after, the impulse P >= 0 on it along n). m_eff inf: fixed."""
    un = ((v - v_s) * n).sum(-1)
    m_eff = torch.as_tensor(m_eff, dtype=v.dtype, device=v.device).expand_as(un)
    ratio = torch.where(torch.isinf(m_eff), torch.ones_like(un), m_eff / (m_eff + m))
    P = torch.where(un < 0, -(1.0 + e) * m * un * ratio, torch.zeros_like(un))
    return v + (P / m)[..., None] * n, P


def sphere_box(c, r: float, pos, rot, half):
    """impact.sphere_box on tensors: a ball (centres c (..., 3)) against boxes (pos (..., 3), rot (..., 3, 3), half
    (..., 3)): (hit, depth, normal from the box to the ball, the box point nearest the ball)."""
    local = ((c - pos)[..., None, :] @ rot)[..., 0, :]                 # rot' (c - pos)
    near = torch.maximum(torch.minimum(local, half), -half)
    d = local - near
    dist = torch.linalg.vector_norm(d, dim=-1)
    k = torch.argmin(half - local.abs(), dim=-1)                      # the centre inside: the thinnest axis
    inside = torch.nn.functional.one_hot(k, 3).to(local.dtype) * torch.where(
        local.gather(-1, k[..., None]) >= 0, 1.0, -1.0)
    n_local = torch.where((dist > 1e-9)[..., None], d / dist.clamp_min(1e-9)[..., None], inside)
    n = (rot @ n_local[..., None])[..., 0]
    point = pos + (rot @ near[..., None])[..., 0]
    return dist < r, r - dist, n, point


def net_contact(p, c: SimpleNamespace = C):
    """court.net_contact: the ball against the net sheet (centre (0, 0, net_top - depth / 2), half sizes (net_t,
    net_half, depth / 2))."""
    pos = torch.tensor([0.0, 0.0, c.net_top - c.net_depth / 2], dtype=p.dtype, device=p.device).expand_as(p)
    half = torch.tensor([c.net_t, c.net_half, c.net_depth / 2], dtype=p.dtype, device=p.device).expand_as(p)
    rot = torch.eye(3, dtype=p.dtype, device=p.device).expand(*p.shape[:-1], 3, 3)
    return sphere_box(p, c.r, pos, rot, half)


def antenna_touch(p, c: SimpleNamespace = C):
    """court.antenna_touch: the ball touches an antenna (a rod at either sideline from the net's bottom up)."""
    z = p[..., 2].clamp(c.net_top - c.net_depth, c.antenna_top)
    out = torch.zeros(p.shape[:-1], dtype=torch.bool, device=p.device)
    for s in (-1.0, 1.0):
        h = torch.hypot(p[..., 0], p[..., 1] - s * c.antenna_y)
        out = out | ((h < c.r + c.antenna_r) & ((p[..., 2] - z).abs() < c.r))
    return out


def crossing(p0, p1):
    """court.crossing: (crossed, the point where the path p0 -> p1 crosses the net's plane x = 0)."""
    x0, x1 = p0[..., 0], p1[..., 0]
    cross = (x0 < 0) != (x1 < 0)
    s = x0 / torch.where(cross, x0 - x1, torch.ones_like(x0))
    return cross, p0 + s[..., None] * (p1 - p0)


def in_crossing_space(pt, c: SimpleNamespace = C):
    """court.in_crossing_space: the whole ball above the net and between the antennae."""
    return (pt[..., 2] - c.r > c.net_top) & (pt[..., 1].abs() + c.r < c.antenna_y)


def in_court(p, c: SimpleNamespace = C):
    """court.in_court: the ball's centre over the court, the lines included."""
    return (p[..., 0].abs() <= c.half_l) & (p[..., 1].abs() <= c.half_w)


# ---------------------------------------------------------------------------------------------- the parts' shapes
def _closest_on_triangles(q, a, b, c):
    """The closest point to q (K, 1, 3) on triangles a, b, c (K, T, 3) (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, q - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = q - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = q - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = (va + vb + vc)
    den = torch.where(den.abs() > 1e-20, den, torch.full_like(den, 1e-20))
    v_, w_ = vb / den, vc / den
    out = a + v_[..., None] * ab + w_[..., None] * ac                                   # inside the face
    sd = lambda x, y: x / torch.where(x - y != 0, x - y, torch.ones_like(x))  # noqa: E731
    e_bc = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    w_bc = (d4 - d3) / torch.where((d4 - d3) + (d5 - d6) != 0, (d4 - d3) + (d5 - d6), torch.ones_like(d4))
    out = torch.where(e_bc[..., None], b + w_bc[..., None] * (c - b), out)
    e_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    out = torch.where(e_ac[..., None], a + sd(d2, d6)[..., None] * ac, out)
    e_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    out = torch.where(e_ab[..., None], a + sd(d1, d3)[..., None] * ab, out)
    out = torch.where(((d6 >= 0) & (d5 <= d6))[..., None], c, out)
    out = torch.where(((d3 >= 0) & (d4 <= d3))[..., None], b, out)
    out = torch.where(((d1 <= 0) & (d2 <= 0))[..., None], a, out)
    return out


def hull_triangles(m, mesh: int) -> np.ndarray:
    """MuJoCo's convex hull of mesh `mesh` (its mesh_graph, the one its collisions use) as triangles (T, 3, 3) in
    the geom's frame, wound outwards."""
    adr = int(m.mesh_graphadr[mesh])
    if adr < 0:
        raise ValueError(f"mesh {mesh} has no convex hull")
    g = m.mesh_graph
    nv, nf = int(g[adr]), int(g[adr + 1])
    faces = np.asarray(g[adr + 2 + 3 * nv + 3 * nf: adr + 2 + 3 * nv + 6 * nf], int).reshape(nf, 3)
    va = int(m.mesh_vertadr[mesh])
    V = np.asarray(m.mesh_vert[va: va + int(m.mesh_vertnum[mesh])], float)
    T = V[faces]
    centre = V[np.unique(faces)].mean(0)
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    flip = ((T[:, 0] - centre) * nrm).sum(-1) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return T


class Shapes:
    """The collision shapes of geoms `geoms` of model m, for the ball's exact distance to them (World.body_hit's
    mj_geomDistance): meshes as their convex hulls' triangles, spheres, cylinders and boxes by their sizes."""
    MESH, SPHERE, CYL, BOX = 0, 1, 2, 3

    def __init__(self, m, geoms, device):
        T = {mujoco.mjtGeom.mjGEOM_MESH: self.MESH, mujoco.mjtGeom.mjGEOM_SPHERE: self.SPHERE,
             mujoco.mjtGeom.mjGEOM_CYLINDER: self.CYL, mujoco.mjtGeom.mjGEOM_BOX: self.BOX}
        kind, tris = [], []
        for g in geoms:
            t = T.get(int(m.geom_type[g]))
            if t is None:
                raise NotImplementedError(f"geom {m.geom(g).name}: type {int(m.geom_type[g])}")
            kind.append(t)
            tris.append(hull_triangles(m, int(m.geom_dataid[g])) if t == self.MESH else None)
        nt = max([len(x) for x in tris if x is not None] or [1])
        tri = np.zeros((len(geoms), nt, 3, 3))
        for k, x in enumerate(tris):
            if x is not None:
                tri[k, :len(x)] = x
                tri[k, len(x):] = x[0]                       # padding: a repeat of a face changes no minimum
        f32 = torch.float32
        self.kind = torch.as_tensor(kind, device=device)
        self.size = torch.as_tensor(np.asarray(m.geom_size)[list(geoms)], dtype=f32, device=device)
        self.rbound = torch.as_tensor(np.asarray(m.geom_rbound)[list(geoms)], dtype=f32, device=device)
        self.tri = torch.as_tensor(tri, dtype=f32, device=device)
        a, b, c = self.tri[:, :, 0], self.tri[:, :, 1], self.tri[:, :, 2]
        nrm = torch.cross(b - a, c - a, dim=-1)
        self.nrm = nrm / torch.linalg.vector_norm(nrm, dim=-1, keepdim=True).clamp_min(1e-12)

    def distance(self, k, q):
        """Shapes k (K,) and points q (K, 3) in their geoms' frames: (signed distance from q to the shape's surface,
        negative inside; the surface point nearest q; the unit vector from that point to q (World.body_hit's normal:
        inwards when q is inside); whether q is off the surface (body_hit: none when it is on it))."""
        kind, size = self.kind[k], self.size[k]
        dist = torch.zeros(len(k), dtype=q.dtype, device=q.device)
        near = torch.zeros_like(q)
        sel = kind == self.MESH
        if bool(sel.any()):
            dist[sel], near[sel] = self._mesh(k[sel], q[sel])
        sel = kind == self.SPHERE
        if bool(sel.any()):
            qs, R = q[sel], size[sel, 0]
            L = torch.linalg.vector_norm(qs, dim=-1)
            dist[sel], near[sel] = L - R, qs / L.clamp_min(1e-12)[:, None] * R[:, None]
        sel = kind == self.CYL
        if bool(sel.any()):
            dist[sel], near[sel] = self._cylinder(q[sel], size[sel, 0], size[sel, 1])
        sel = kind == self.BOX
        if bool(sel.any()):
            qs, half = q[sel], size[sel]
            _, depth, n, x = sphere_box(qs, 0.0, torch.zeros_like(qs),
                                          torch.eye(3, device=q.device).expand(len(qs), 3, 3), half)
            inner = (half - qs.abs()).min(-1).values
            dist[sel] = torch.where(depth < 0, -depth, -inner)
            near[sel] = torch.where((depth < 0)[:, None], x, qs + n * inner[:, None])
        gap = q - near
        L = torch.linalg.vector_norm(gap, dim=-1)
        return dist, near, gap / L.clamp_min(1e-12)[:, None], L >= 1e-9

    def _mesh(self, k, q):
        a, b, c = self.tri[k, :, 0], self.tri[k, :, 1], self.tri[k, :, 2]
        x = _closest_on_triangles(q[:, None, :], a, b, c)                 # (K, T, 3)
        d = torch.linalg.vector_norm(q[:, None, :] - x, dim=-1)
        j = d.argmin(-1)
        r = torch.arange(len(k), device=q.device)
        near, dout = x[r, j], d[r, j]
        plane = ((q[:, None, :] - a) * self.nrm[k]).sum(-1)              # (K, T): > 0 outside that face
        top = plane.max(-1)
        inside = top.values <= 0                                         # inside: the nearest face's plane
        fn = self.nrm[k][r, top.indices]
        return torch.where(inside, top.values, dout), torch.where(inside[:, None], q - fn * top.values[:, None], near)

    @staticmethod
    def _cylinder(q, R, hh):
        rho = torch.linalg.vector_norm(q[:, :2], dim=-1)
        u = q[:, :2] / rho.clamp_min(1e-12)[:, None]
        cxy = q[:, :2] * torch.clamp(R / rho.clamp_min(1e-12), max=1.0)[:, None]
        cz = q[:, 2].clamp(-hh, hh)
        x = torch.cat([cxy, cz[:, None]], -1)
        d_out = torch.linalg.vector_norm(q - x, dim=-1)
        side, cap = R - rho, hh - q[:, 2].abs()
        inside = (side >= 0) & (cap >= 0)
        to_side = side <= cap
        zs = torch.sign(q[:, 2]) + (q[:, 2] == 0).to(q.dtype)
        x_in = torch.where(to_side[:, None], torch.cat([u * R[:, None], q[:, 2:]], -1),
                           torch.cat([q[:, :2], (zs * hh)[:, None]], -1))
        dist = torch.where(inside, -torch.minimum(side, cap), d_out)
        return dist, torch.where(inside[:, None], x_in, x)


# ---------------------------------------------------------------------------------------------- the twin's ball
class BallPhysics:
    """The ball of every world of a court twin `tw` (module docstring). tw gives: m (MjModel), wm / wd (MuJoCo Warp),
    n_envs, dev, qvel, and World's indices: palm_geoms (R, 2), parts (R lists of geoms), pelvis_bodies (R,),
    robot_dofs (R, 35), stops (R lists of (dof, qpos address, lo, hi))."""

    def __init__(self, tw, numbers_path: str = NUMBERS):
        import warp as wp
        self.tw, self.c = tw, (C if numbers_path == NUMBERS else numbers(numbers_path))
        c, m, dev, N = self.c, tw.m, tw.dev, tw.n_envs
        if abs(c.sub * c.dt - c.h) > 1e-12 or abs(float(m.opt.timestep) - c.h) > 1e-12:
            raise ValueError("the twin's physics step must be the match's (whole ball steps)")
        self.dev, self.N = dev, N
        L = torch.long
        cpu = lambda x: torch.as_tensor(x).cpu().numpy() if torch.is_tensor(x) else np.asarray(x)  # noqa: E731
        self.palm = torch.as_tensor(cpu(tw.palm_geoms), dtype=L, device=dev)                # (R, 2)
        self.R = R = self.palm.shape[0]
        self.palm_half = torch.as_tensor(np.asarray(m.geom_size)[self.palm.cpu().numpy()], dtype=torch.float32,
                                         device=dev)                                         # (R, 2, 3)
        P = max(len(p) for p in tw.parts)                                                  # parts: lists
        self.P = P
        pg = np.full((R, P), -1, int)
        for i, ps in enumerate(tw.parts):
            pg[i, :len(ps)] = ps
        self.part = torch.as_tensor(pg, dtype=L, device=dev)                                # (R, P), -1 pad
        flat = sorted({int(g) for g in pg.ravel() if g >= 0})
        self.shapes = Shapes(m, flat, dev)
        sid = np.full(m.ngeom, -1, int)
        sid[flat] = np.arange(len(flat))
        self.part_shape = torch.as_tensor(np.where(pg >= 0, sid[np.maximum(pg, 0)], -1), dtype=L, device=dev)
        self.pelvis = torch.as_tensor(cpu(tw.pelvis_bodies), dtype=L, device=dev)
        dofs = cpu(tw.robot_dofs).astype(int)                                                # (R, 35)
        self.dofs = torch.as_tensor(dofs, dtype=L, device=dev)
        self.geom_body = torch.as_tensor(np.asarray(m.geom_bodyid), dtype=L, device=dev)
        self.body_root = torch.as_tensor(np.asarray(m.body_rootid), dtype=L, device=dev)
        # the degrees of freedom of robot i (its 35, in order) that move each body: mj_jac's chain
        anc = np.zeros((m.nbody, dofs.shape[1]), bool)
        dof_body = np.asarray(m.dof_bodyid)
        for b in range(m.nbody):
            chain, x = set(), b
            while x > 0:
                chain.add(x)
                x = int(m.body_parentid[x])
            for i in range(R):
                for k, dof in enumerate(dofs[i]):
                    if dof_body[dof] in chain:
                        anc[b, k] = True
        self.anc = torch.as_tensor(anc, device=dev)
        # each robot's block of MuJoCo Warp's sparse mass matrix (CSR: M_rowadr, M_colind) as gather indices
        wm = tw.wm
        ra, nnz, ci = (np.asarray(getattr(wm, f).numpy()) for f in ("M_rowadr", "M_rownnz", "M_colind"))
        full = np.full((m.nv, m.nv), -1, int)
        for row in range(m.nv):
            for e in range(ra[row], ra[row] + nnz[row]):
                full[row, ci[e]] = full[ci[e], row] = e
        self.m_idx = torch.as_tensor(np.stack([full[np.ix_(d, d)] for d in dofs]), dtype=L, device=dev)  # (R,35,35)
        S = max(len(s) for s in tw.stops)
        st = np.zeros((R, max(S, 1), 4))
        sv = np.zeros((R, max(S, 1)), bool)
        for i, ss in enumerate(tw.stops):
            pos = {int(d): k for k, d in enumerate(dofs[i])}
            for j, (dof, qa, lo, hi) in enumerate(ss):
                st[i, j] = (pos[int(dof)], qa, lo, hi)
                sv[i, j] = True
        self.stop_k = torch.as_tensor(st[..., 0], dtype=L, device=dev)
        self.stop_q = torch.as_tensor(st[..., 1], dtype=L, device=dev)
        self.stop_lo = torch.as_tensor(st[..., 2], dtype=torch.float32, device=dev)
        self.stop_hi = torch.as_tensor(st[..., 3], dtype=torch.float32, device=dev)
        self.stop_ok = torch.as_tensor(sv, device=dev)
        # MuJoCo Warp's data as torch views (no copies)
        t, d = wp.to_torch, tw.wd
        self.geom_xpos, self.geom_xmat = t(d.geom_xpos), t(d.geom_xmat)
        self.xpos, self.cvel, self.com = t(d.xpos), t(d.cvel), t(d.subtree_com)
        self.cdof, self.M, self.qpos = t(d.cdof), t(d.M), t(d.qpos)
        # the ball
        z3 = lambda: torch.zeros(N, 3, device=dev)  # noqa: E731
        self.p = torch.tensor(PARKED, device=dev).repeat(N, 1)
        self.v, self.wind, self.palm_v = z3(), z3(), z3()
        self.top, self.top_before = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
        self.held = torch.full((N,), -1, dtype=L, device=dev)
        self.live = torch.zeros(N, dtype=torch.bool, device=dev)
        self.palm_v_ok = torch.zeros(N, dtype=torch.bool, device=dev)
        self.lifted = torch.zeros(N, dtype=torch.bool, device=dev)
        self.lifted_t = torch.zeros(N, dtype=torch.float64, device=dev)
        self._g = torch.tensor([0.0, 0.0, c.g], device=dev)
        self.STATE = ("p", "v", "wind", "palm_v", "top", "top_before", "held", "live", "palm_v_ok", "lifted",
                      "lifted_t")

    # ------------------------------------------------------------------ setting it
    def _ids(self, ids):
        return torch.arange(self.N, device=self.dev) if ids is None else \
            torch.as_tensor(ids, device=self.dev).long().reshape(-1)

    def launch(self, ids, p, v):
        """The balls of worlds ids in flight from p at v ((k, 3) or (3,)) now."""
        ids = self._ids(ids)
        k = len(ids)
        self.p[ids] = torch.as_tensor(p, dtype=torch.float32, device=self.dev).expand(k, 3)
        self.v[ids] = torch.as_tensor(v, dtype=torch.float32, device=self.dev).expand(k, 3)
        self.top[ids] = self.p[ids, 2]
        self.top_before[ids] = self.p[ids, 2]
        self.held[ids] = -1
        self.live[ids] = True
        self.lifted[ids] = False
        self.palm_v_ok[ids] = False

    def hold(self, ids, robot):
        """The balls of worlds ids rest on robot `robot`'s left palm (a server before its toss; World.hold)."""
        ids = self._ids(ids)
        self.held[ids] = torch.as_tensor(robot, dtype=torch.long, device=self.dev).expand(len(ids))
        self.live[ids] = True
        self.lifted[ids] = False
        self.palm_v_ok[ids] = False

    def clear(self, ids=None):
        """No ball in play in worlds ids (default all): parked as the match parks it."""
        ids = self._ids(ids)
        self.p[ids] = torch.tensor(PARKED, device=self.dev)
        self.v[ids] = 0.0
        self.held[ids] = -1
        self.live[ids] = False
        self.lifted[ids] = False
        self.palm_v_ok[ids] = False

    def set_wind(self, ids, w):
        """The wind of worlds ids ((k, 3) or (3,), horizontal: the match's is)."""
        ids = self._ids(ids)
        self.wind[ids] = torch.as_tensor(w, dtype=torch.float32, device=self.dev).expand(len(ids), 3)

    def snapshot(self, ids=None) -> dict:
        ids = self._ids(ids)
        return {k: getattr(self, k)[ids].clone() for k in self.STATE}

    def restore(self, ids, snap: dict):
        ids = self._ids(ids)
        for k in self.STATE:
            getattr(self, k)[ids] = snap[k].to(self.dev)

    @staticmethod
    def mirror_snapshot(snap: dict) -> dict:
        """A snapshot seen from the other half (x, y -> -x, -y: 180 degrees about z, court.py's frame); held keeps
        its robot index (map it to the other side's robot yourself)."""
        out = dict(snap)
        for k in ("p", "v", "wind", "palm_v"):
            x = snap[k]
            out[k] = torch.cat([-x[..., :2], x[..., 2:]], -1)
        return out

    # ------------------------------------------------------------------ one physics step
    def after_physics(self, ev, s: int):
        """World.ball_step for every world after physics step s (0 .. SUB-1) of the control step: the held balls
        carried, the free ones BALL_SUB steps of their own; events into ev (StepEvents) at physics slot s and ball
        slots s * BALL_SUB + j."""
        carry = self.live & (self.held >= 0)
        if bool(carry.any()):
            self._carry(ev, s, carry)
        free = self.live & (self.held < 0) & ~carry
        for j in range(self.c.sub):
            self._substep(ev, s * self.c.sub + j, free & self.live)

    def _point_velocity(self, w, body, point):
        """impact.point_velocity: the velocity of a point moving with `body` (MuJoCo Warp's cvel: angular, linear at
        the subtree's centre of mass of its root)."""
        cv = self.cvel[w, body].float()
        r = point - self.com[w, self.body_root[body]].float()
        return cv[:, 3:] + torch.cross(cv[:, :3], r, dim=-1)

    def _carry(self, ev, s, mask):
        c = self.c
        w = mask.nonzero().flatten()
        i = self.held[w]
        g = self.palm[i, c.serve_palm]
        R = self.geom_xmat[w, g].float().reshape(-1, 3, 3)
        n = R[:, :, 1]
        n = torch.where((n[:, 2] >= 0)[:, None], n, -n)
        pp = self.geom_xpos[w, g].float() + n * (c.r + self.palm_half[i, c.serve_palm, 1])[:, None]
        v = self._point_velocity(w, self.geom_body[g], pp - n * c.r)
        a = torch.where(self.palm_v_ok[w][:, None], (v - self.palm_v[w]) / c.h, torch.zeros_like(v))
        self.palm_v[w], self.palm_v_ok[w] = v, True
        t = torch.round(ev.t_phys[s, w] * 1e4) / 1e4                    # carry(round(time, 4))
        resting = ~self.lifted[w]
        self.p[w] = torch.where(resting[:, None], pp, self.p[w])
        self.v[w] = torch.where(resting[:, None], v, self.v[w])
        self.top[w] = torch.where(resting, pp[:, 2], self.top[w])
        rolls = resting & (n[:, 2] < c.cos_grip)
        pushed = resting & ~rolls & ((a * n).sum(-1) >= (self._g * n).sum(-1))
        lifts = resting & ~rolls & ~pushed
        self.lifted[w] = self.lifted[w] | lifts
        self.lifted_t[w] = torch.where(lifts, t, self.lifted_t[w])
        flying = self.lifted[w]
        p, vv, top = self.p[w], self.v[w], self.top[w]
        for _ in range(c.sub):
            p1, v1 = fly(p, vv, self.wind[w], c)
            p, vv = torch.where(flying[:, None], p1, p), torch.where(flying[:, None], v1, vv)
            top = torch.where(flying, torch.maximum(top, p[:, 2]), top)
        gap = ((p - pp) * n).sum(-1)
        back = flying & (gap <= 0)
        p = torch.where(back[:, None], pp, p)
        vv = torch.where(back[:, None], v, vv)
        self.p[w], self.v[w], self.top[w] = p, vv, top
        self.lifted[w] = flying & ~back
        gone = flying & (gap > c.lift)
        toss = rolls | gone
        if bool(toss.any()):
            tw_ = w[toss]
            ev.toss[s, tw_] = True
            ev.toss_t[s, tw_] = torch.where(rolls[toss], t[toss], self.lifted_t[tw_])
            ev.toss_robot[s, tw_] = self.held[tw_]
            self.held[tw_] = -1
            self.palm_v_ok[tw_] = False
            self.lifted[tw_] = False

    def _substep(self, ev, b: int, act):
        """World.ball_substep for the worlds act: the flight, the robots, the net, the plane, the antennae, the sand."""
        c = self.c
        p0 = self.p
        p1, v1 = fly(self.p, self.v, self.wind, c)
        self.p = torch.where(act[:, None], p1, self.p)
        self.v = torch.where(act[:, None], v1, self.v)
        self.top = torch.where(act, torch.maximum(self.top, self.p[:, 2]), self.top)
        near = act[:, None] & (torch.linalg.vector_norm(self.xpos[:, self.pelvis].float() - self.p[:, None, :], dim=-1)
                               <= c.near)
        if bool(near.any()):
            self._robots(ev, b, near)
        at_net = act & (self.p[:, 0].abs() < c.r + c.net_t + c.eps)
        hit, depth, n, point = net_contact(self.p, c)
        hit = at_net & hit
        if bool(hit.any()):
            vb, _ = bounce(self.v, n, torch.zeros_like(n), c.e_net, c.m, math.inf)
            self.v = torch.where(hit[:, None], vb, self.v)
            self.p = torch.where(hit[:, None], point + n * c.r, self.p)
        cross, pt = crossing(p0, self.p)
        cross = act & cross
        under = cross & (pt[:, 2] + c.r < c.net_top - c.net_depth)
        over = cross & ~under
        ev.under[b] |= under
        ev.cross[b] |= over
        ev.cross_point[b] = torch.where(over[:, None], pt, ev.cross_point[b])
        ev.cross_inside[b] = torch.where(over, in_crossing_space(pt, c), ev.cross_inside[b])
        ev.antenna[b] |= act & antenna_touch(self.p, c)
        land = act & (self.p[:, 2] <= c.r)
        ev.land[b] |= land
        ev.land_point[b] = torch.where(land[:, None], self.p[:, :2], ev.land_point[b])
        ev.land_top[b] = torch.where(land, self.top, ev.land_top[b])
        self.live = self.live & ~land                                    # it stops there (the rally is over)

    # ------------------------------------------------------------------ the robots
    def _hits(self, w, near, start):
        """Every contact slot of worlds w (K,) in the match's order (robot i: its 2 palms, then its P parts) at the
        balls as they are now, slots before start (K,) left out: (hit (K, O), depth, normal, point (K, O, 3))."""
        c, R, P = self.c, self.R, self.P
        K = len(w)
        p = self.p[w]
        g = self.palm                                                            # (R, 2)
        pos = self.geom_xpos[w][:, g].float()                                    # (K, R, 2, 3)
        rot = self.geom_xmat[w][:, g].float().reshape(K, R, 2, 3, 3)
        hit_p, dep_p, n_p, x_p = sphere_box(p[:, None, None, :], c.r, pos, rot, self.palm_half)
        dep_b = torch.zeros(K, R, P, device=self.dev)
        n_b, x_b = torch.zeros(K, R, P, 3, device=self.dev), torch.zeros(K, R, P, 3, device=self.dev)
        hit_b = torch.zeros(K, R, P, dtype=torch.bool, device=self.dev)
        gp = self.part.clamp_min(0)                                               # (R, P)
        gpos = self.geom_xpos[w][:, gp].float()                                   # (K, R, P, 3)
        reach = self.shapes.rbound[self.part_shape.clamp_min(0)] + (c.r + c.eps)  # (R, P)
        cand = (self.part >= 0) & near[:, :, None] & \
            (((gpos - p[:, None, None, :]) ** 2).sum(-1) <= reach * reach)
        if bool(cand.any()):
            kk, ii, jj = cand.nonzero(as_tuple=True)
            gg = gp[ii, jj]
            gr = self.geom_xmat[w[kk], gg].float().reshape(-1, 3, 3)
            q = ((p[kk] - gpos[kk, ii, jj])[:, None, :] @ gr)[:, 0]              # the ball in the geom's frame
            dist, x, n, off = self.shapes.distance(self.part_shape[ii, jj], q)
            hb = (dist < c.r) & off
            hit_b[kk, ii, jj] = hb
            dep_b[kk, ii, jj] = c.r - dist
            n_b[kk, ii, jj] = (gr @ n[:, :, None])[:, :, 0]
            x_b[kk, ii, jj] = gpos[kk, ii, jj] + (gr @ x[:, :, None])[:, :, 0]
        hit = torch.cat([hit_p & near[:, :, None], hit_b], 2).reshape(K, -1)    # (K, R * (2 + P))
        dep = torch.cat([dep_p, dep_b], 2).reshape(K, -1)
        nn = torch.cat([n_p, n_b], 2).reshape(K, -1, 3)
        xx = torch.cat([x_p, x_b], 2).reshape(K, -1, 3)
        O = hit.shape[1]
        hit = hit & (torch.arange(O, device=self.dev)[None, :] >= start[:, None])
        return hit, dep, nn, xx

    def _robots(self, ev, b, near):
        """The ball against the robots near it, contact after contact in the match's order (a contact moves the ball:
        the slots after it are checked again)."""
        S = 2 + self.P
        w = near.any(-1).nonzero().flatten()
        start = torch.zeros(len(w), dtype=torch.long, device=self.dev)
        nr = near[w]
        for _ in range(self.R * S):
            hit, dep, n, x = self._hits(w, nr, start)
            has = hit.any(-1)
            if not bool(has.any()):
                return
            w, nr, hit, dep, n, x = w[has], nr[has], hit[has], dep[has], n[has], x[has]
            o = hit.float().argmax(-1)                                            # the first slot that hits
            r_ = torch.arange(len(w), device=self.dev)
            i, k = o // S, o % S
            is_palm = k < 2
            g = torch.where(is_palm, self.palm[i, k.clamp(max=1)], self.part[i, (k - 2).clamp_min(0)])
            e = torch.where(is_palm, torch.full_like(o, 0, dtype=torch.float32) + self.c.e_hand,
                            torch.full_like(o, 0, dtype=torch.float32) + self.c.e_body)
            P = self._contact(w, i, g, dep[r_, o], n[r_, o], x[r_, o], e)
            touched = P > 0
            if bool(touched.any()):
                wt, it = w[touched], i[touched]
                first = ~ev.touch[b, wt, it]
                wf, i_f = wt[first], it[first]
                ev.touch[b, wf, i_f] = True
                ev.touch_part[b, wf, i_f] = torch.where(is_palm[touched][first], PALM, BODY).to(ev.touch_part.dtype)
                ev.touch_at[b, wf, i_f] = self.geom_xpos[wf, g[touched][first]].to(ev.touch_at.dtype)
                ev.touch_vx[b, wf, i_f] = self.v[wf, 0].to(ev.touch_vx.dtype)
                ev.touch_top[b, wf, i_f] = self.top_before[wf].to(ev.touch_top.dtype)
            start = o + 1

    def effective_mass(self, w, i, g, point, n):
        """impact.effective_mass for contacts (K,) of robots i in worlds w with geoms g at points (K, 3) along n:
        (m_eff (K,), the robot's qvel change per unit impulse on the ball over its dofs (K, 35))."""
        body = self.geom_body[g]
        cd = self.cdof[w[:, None], self.dofs[i]].float()                        # (K, 35, 6): angular, linear
        off = point - self.com[w, self.body_root[body]].float()
        J = cd[..., 3:] + torch.cross(cd[..., :3], off[:, None, :].expand_as(cd[..., :3]), dim=-1)
        J = J * self.anc[body][..., None]
        jn = (J * n[:, None, :]).sum(-1).double()                               # (K, 35)
        idx = self.m_idx[i]                                                      # (K, 35, 35)
        Mb = torch.where(idx >= 0, self.M[w[:, None, None], idx.clamp_min(0)], 0.0).double()
        eye = torch.eye(Mb.shape[-1], dtype=Mb.dtype, device=self.dev)
        free = torch.ones_like(jn, dtype=torch.bool)
        sk, sq = self.stop_k[i], self.stop_q[i]                                 # (K, S)
        qa = self.qpos[w[:, None], sq].float()
        on_hi = self.stop_ok[i] & (qa >= self.stop_hi[i] - self.c.stop_tol)
        on_lo = self.stop_ok[i] & (qa <= self.stop_lo[i] + self.c.stop_tol)
        for _ in range(jn.shape[1] + 1):
            both = free[:, :, None] & free[:, None, :]
            A = torch.where(both, Mb, eye.expand_as(Mb))
            dq = torch.linalg.solve(A, torch.where(free, jn, 0.0))
            react = -dq.gather(1, sk)
            push = free.gather(1, sk) & ((on_hi & (react > 0)) | (on_lo & (react < 0)))
            if not bool(push.any()):
                break
            free = free.scatter(1, sk, free.gather(1, sk) & ~push)
        m_eff = 1.0 / (jn * dq).sum(-1)
        return m_eff.float(), dq.float()

    def _contact(self, w, i, g, depth, n, point, e):
        """World.contact for contacts (K,): the impulse, the robot's reaction, the ball out of the overlap; P (K,)."""
        m_eff, per = self.effective_mass(w, i, g, point, n)
        vs = self._point_velocity(w, self.geom_body[g], point)
        v1, P = bounce(self.v[w], n, vs, e, self.c.m, m_eff)
        self.v[w] = v1
        dq = self.tw.qvel[w[:, None], self.dofs[i]] - (P[:, None] * per).to(self.tw.qvel.dtype)
        self.tw.qvel[w[:, None], self.dofs[i]] = dq
        self.p[w] = self.p[w] + n * depth[:, None]
        up = P > 0
        self.top_before[w] = torch.where(up, self.top[w], self.top_before[w])
        self.top[w] = torch.where(up, self.p[w, 2], self.top[w])
        return P


__all__ = ["BallPhysics", "Shapes", "numbers", "fly", "advance", "bounce", "sphere_box", "net_contact",
           "antenna_touch", "crossing", "in_crossing_space", "in_court", "hull_triangles", "PALM", "BODY", "C"]
