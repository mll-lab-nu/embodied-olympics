"""The ball in torch, batched over environments: the match's laws (court.py Ball, impact.py, b9.py judge), for the
receiver's training (receiver_task.py). Every function takes and returns tensors of a batch B.

  fly(p, v, wind, dt)                      one step of the ball's flight (court.Ball.fly: gravity, quadratic drag on
                                           the velocity relative to the air; semi-implicit Euler)
  sphere_box(c, r, pos, rot, half)         the ball against oriented boxes (impact.sphere_box): (hit, depth, n, point)
  effective_mass(M, jp, n, free)           impact.effective_mass from the joint-space inertia and the contact point's
                                           Jacobian, the joints on their stops locked round by round
  bounce(v, n, v_s, e, m, m_eff)           impact.bounce
  judge(p, v, wind, rise)                  b9.judge for a receive on the half x > 0: (good, rise, end point)
  paths(p0, v0, wind, dt, steps)           the flights (Flight.path's constant-acceleration steps): (P, V) [N, T, 3]
"""
from __future__ import annotations

import math

import torch

G = 9.81


class Ball:
    """The match's ball and court constants (sport.toml [spec], court.py)."""

    def __init__(self, spec: dict, court) -> None:
        b = spec["ball"]
        self.r, self.m = b["diameter_m"] / 2, b["mass_kg"]
        self.k = 0.5 * spec["air_density_kg_m3"] * b["cd"] * math.pi * self.r ** 2 / self.m   # drag per metre
        self.e_hand, self.e_body = b["restitution_hand"], b["restitution_body"]
        self.half_l, self.half_w = court.HALF_L, court.HALF_W
        self.net_top, self.antenna_y = court.NET_TOP, court.ANTENNA_Y

    def accel(self, v, wind):
        u = v - wind
        a = -self.k * torch.linalg.norm(u, dim=-1, keepdim=True) * u
        a[..., 2] -= G
        return a

    def fly(self, p, v, wind, dt: float):
        """court.Ball.fly: v += (g + drag / m) dt; p += v dt."""
        v = v + self.accel(v, wind) * dt
        return p + v * dt, v

    def paths(self, p0, v0, wind, dt: float, steps: int):
        """Flight.path's steps (constant acceleration over each dt): positions and velocities [N, steps + 1, 3]."""
        P, V = [p0], [v0]
        p, v = p0, v0
        for _ in range(steps):
            a = self.accel(v, wind)
            p = p + v * dt + 0.5 * a * dt * dt
            v = v + a * dt
            P.append(p)
            V.append(v)
        return torch.stack(P, 1), torch.stack(V, 1)

    def judge(self, p, v, wind, rise: float, dt: float = 0.02, t_max: float = 6.0):
        """b9.judge on the half x > 0 for a ball at p, v just after the receive (B): (good, rise, end point (B, 2),
        pass: True if it comes down on the half x > 0). Good: it rises at least `rise` above p, crosses the net (if
        it does) inside the crossing space and comes down inside the court."""
        z0 = p[:, 2].clone()
        top = z0.clone()
        end = p[:, :2].clone()
        alive = torch.ones_like(z0, dtype=torch.bool)
        bad = torch.zeros_like(alive)
        for _ in range(int(round(t_max / dt))):
            a = self.accel(v, wind)
            p1 = p + v * dt + 0.5 * a * dt * dt
            v = v + a * dt
            c = alive & (torch.sign(p[:, 0]) != torch.sign(p1[:, 0]))
            if c.any():
                s = (p[:, 0] / (p[:, 0] - p1[:, 0]).clamp_min(1e-12)).unsqueeze(-1)
                cp = p + s * (p1 - p)
                inside = (cp[:, 2] - self.r > self.net_top) & (cp[:, 1].abs() + self.r < self.antenna_y)
                bad |= c & ~inside
            top = torch.where(alive, torch.maximum(top, p1[:, 2]), top)
            down = alive & (p1[:, 2] < self.r)
            end = torch.where(down.unsqueeze(-1), p1[:, :2], end)
            alive &= ~down
            p = p1
            if not alive.any():
                break
        end = torch.where(alive.unsqueeze(-1), p[:, :2], end)
        risen = top - z0
        inside = (end[:, 0].abs() <= self.half_l) & (end[:, 1].abs() <= self.half_w)
        return (risen >= rise) & ~bad & inside, risen, end, end[:, 0] > 0


def sphere_box(c, r: float, pos, rot, half):
    """The ball (centres c [B, 3]) against boxes (pos [B, K, 3], rot [B, K, 3, 3] columns = the box's axes, half [K, 3]
    or [B, K, 3]): (hit [B, K], depth [B, K], normal from the box to the ball [B, K, 3], the box point nearest the
    ball [B, K, 3]). impact.sphere_box: a centre inside the box is pushed out along the thinnest axis."""
    d = c.unsqueeze(1) - pos
    local = torch.einsum("bkji,bkj->bki", rot, d)
    near = torch.maximum(torch.minimum(local, half), -half)
    off = local - near
    dist = torch.linalg.norm(off, dim=-1)
    hit = dist < r
    inside = dist <= 1e-9
    n_local = off / dist.clamp_min(1e-9).unsqueeze(-1)
    if inside.any():
        k = torch.argmin(half.expand_as(local) - local.abs(), dim=-1)
        axis = torch.nn.functional.one_hot(k, 3).to(local.dtype) * torch.where(local >= 0, 1.0, -1.0)
        n_local = torch.where(inside.unsqueeze(-1), axis, n_local)
    n = torch.einsum("bkij,bkj->bki", rot, n_local)
    point = pos + torch.einsum("bkij,bkj->bki", rot, near)
    return hit, r - dist, n, point


def effective_mass(M, jp, n, free, stops, q, tol: float = 0.01, rounds: int = 4):
    """impact.effective_mass, batched: M [B, nv, nv] the joint-space inertia, jp [B, 3, nv] the contact point's
    translational Jacobian, n [B, 3] the unit normal towards the ball, free [B, nv] the robot's degrees of freedom;
    stops: (dof index [S], qpos value index [S], lo [S], hi [S]) of the limited hinges; q [B, nq]. A joint within tol
    of a stop that the reaction (-dq) pushes further in is locked, round by round. (m_eff [B], dq [B, nv]: the robot's
    velocity change per unit impulse on the ball; the reaction to impulse P is -P dq)."""
    dof, qadr, lo, hi = stops
    jn = torch.einsum("bin,bi->bn", jp, n)
    eye = torch.eye(M.shape[-1], device=M.device, dtype=M.dtype)
    F = free.to(M.dtype)
    qs = q[:, qadr]
    for _ in range(rounds):
        Mf = M * F.unsqueeze(-1) * F.unsqueeze(-2) + eye * (1.0 - F).unsqueeze(-1)
        dq = torch.linalg.solve(Mf, (jn * F).unsqueeze(-1)).squeeze(-1) * F
        react = -dq[:, dof]
        push = ((qs >= hi - tol) & (react > 0)) | ((qs <= lo + tol) & (react < 0))
        push &= F[:, dof] > 0
        if not push.any():
            break
        F = F.clone()
        F[:, dof] = torch.where(push, torch.zeros_like(react), F[:, dof])
    return 1.0 / (jn * dq).sum(-1).clamp_min(1e-9), dq


def bounce(v, n, v_s, e, m: float, m_eff):
    """impact.bounce: (v', P) with P = 0 where they separate."""
    un = ((v - v_s) * n).sum(-1)
    P = torch.where(un < 0, -(1.0 + e) * m * un * m_eff / (m_eff + m), torch.zeros_like(un))
    return v + (P / m).unsqueeze(-1) * n, P
