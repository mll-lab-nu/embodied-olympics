"""ball_shots: incoming balls for the court twin's worlds, drawn from ranges you give and flown on the GPU with the
match's ball (seat/ball_gpu.py's law, the numbers of seat/ball_twin.json), kept when they do what you ask. Only
ranges: where the other side hits, how fast, how steep, where the ball must come down, the wind. Defaults are the
match's own: the service zone and the court's lines (court.py, referee.py 12.4.3), the wind up to [spec]
wind_max_m_s.

    import ball_shots as BS
    shots = BS.ShotSampler(device="cuda:0", seed=0)
    s = shots.serves(4096)                  # legal services from behind the far end line into your court
    s = shots.rally(4096)                   # balls played over from anywhere on the far half into your court
    tw.ball.set_wind(ids, s["wind"]); tw.launch(ids, s["p"], s["v"], to_side=-1, at_step=...)

The frame is the match's (court.py): the net the plane x = 0, the receiving half x < 0 (to_side=-1; to_side=+1
mirrors every sample to the other half: x, y -> -x, -y). A sample: p, v, wind (n, 3) float32; land (n, 2), t (the
flight time to the sand, s), apex, cross (the point where it crosses the net's plane), clearance (the ball's bottom
over the net's top there), flown with flight() (float64, one Warp kernel, a thread per ball):

    flight(p, v, wind) -> kind (LAND, or AIR if still flying after max_s), land, t, apex, crosses (how many times it
                          crossed the net's plane over the net), cross (the first), inside (in the crossing space),
                          under (it passed under the net), antenna (it touched one), net (it touched the net)

A ball is kept when it crosses the net once, inside the crossing space with net_margin to spare, touches neither the
net nor an antenna, lands inside your court line_margin inside the lines and flies for flight_s.
"""
from __future__ import annotations

import math

import torch
import warp as wp

import ball_gpu as BG

C = BG.C
AIR, LAND = 0, 1

wp.init()


@wp.kernel
def _flight_kernel(p0: wp.array2d(dtype=wp.float64), v0: wp.array2d(dtype=wp.float64),
                   wind: wp.array2d(dtype=wp.float64), n_max: int, dt: wp.float64, kd: wp.float64, g: wp.float64,
                   r: wp.float64, net_top: wp.float64, net_depth: wp.float64, net_half: wp.float64,
                   net_t: wp.float64, e_net: wp.float64, eps: wp.float64, ant_y: wp.float64, ant_top: wp.float64,
                   ant_r: wp.float64,
                   kind: wp.array(dtype=wp.int32), land: wp.array2d(dtype=wp.float64), t_land: wp.array(dtype=wp.float64),
                   apex: wp.array(dtype=wp.float64), crosses: wp.array(dtype=wp.int32),
                   cross: wp.array2d(dtype=wp.float64), inside: wp.array(dtype=wp.int32),
                   under: wp.array(dtype=wp.int32), antenna: wp.array(dtype=wp.int32), net: wp.array(dtype=wp.int32)):
    i = wp.tid()
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    px = p0[i, 0]
    py = p0[i, 1]
    pz = p0[i, 2]
    vx = v0[i, 0]
    vy = v0[i, 1]
    vz = v0[i, 2]
    wx = wind[i, 0]
    wy = wind[i, 1]
    wz = wind[i, 2]
    top = pz
    kind[i] = 0
    crosses[i] = 0
    inside[i] = 0
    under[i] = 0
    antenna[i] = 0
    net[i] = 0
    t_land[i] = wp.float64(-1.0)
    nz = net_top - net_depth * wp.float64(0.5)
    k = int(0)
    done = int(0)
    while k < n_max and done == 0:
        ax = px
        ay = py
        az = pz
        ux = vx - wx                                    # court.Ball.fly: drag on the velocity in the wind
        uy = vy - wy
        uz = vz - wz
        s = wp.sqrt(ux * ux + uy * uy + uz * uz)
        vx = vx - kd * s * ux * dt
        vy = vy - kd * s * uy * dt
        vz = vz + (g - kd * s * uz) * dt
        px = px + vx * dt
        py = py + vy * dt
        pz = pz + vz * dt
        top = wp.max(top, pz)
        if wp.abs(px) < r + net_t + eps:                # court.net_contact: the sheet, fixed, restitution e_net
            lx = px
            ly = py
            lz = pz - nz
            cx = wp.clamp(lx, -net_t, net_t)
            cy = wp.clamp(ly, -net_half, net_half)
            cz = wp.clamp(lz, -net_depth * wp.float64(0.5), net_depth * wp.float64(0.5))
            dx = lx - cx
            dy = ly - cy
            dz = lz - cz
            dist = wp.sqrt(dx * dx + dy * dy + dz * dz)
            if dist < r:
                net[i] = 1
                nx = zero
                ny = zero
                nzz = zero
                if dist > wp.float64(1e-9):
                    nx = dx / dist
                    ny = dy / dist
                    nzz = dz / dist
                else:
                    gx = net_t - wp.abs(lx)
                    gy = net_half - wp.abs(ly)
                    gz = net_depth * wp.float64(0.5) - wp.abs(lz)
                    if gx <= gy and gx <= gz:
                        nx = wp.where(lx >= zero, one, -one)
                    elif gy <= gz:
                        ny = wp.where(ly >= zero, one, -one)
                    else:
                        nzz = wp.where(lz >= zero, one, -one)
                un = vx * nx + vy * ny + vz * nzz
                if un < zero:
                    vx = vx - (one + e_net) * un * nx
                    vy = vy - (one + e_net) * un * ny
                    vz = vz - (one + e_net) * un * nzz
                px = cx + nx * r
                py = cy + ny * r
                pz = cz + nz + nzz * r
        if (ax < zero) != (px < zero):                  # court.crossing: the net's plane
            f = ax / (ax - px)
            qy = ay + f * (py - ay)
            qz = az + f * (pz - az)
            if qz + r < net_top - net_depth:
                under[i] = 1
            else:
                if crosses[i] == 0:
                    cross[i, 0] = zero
                    cross[i, 1] = qy
                    cross[i, 2] = qz
                    if qz - r > net_top and wp.abs(qy) + r < ant_y:
                        inside[i] = 1
                crosses[i] = crosses[i] + 1
        zc = wp.clamp(pz, net_top - net_depth, ant_top)  # court.antenna_touch
        for sgn in range(2):
            sy = wp.float64(2 * sgn - 1)
            h = wp.sqrt(px * px + (py - sy * ant_y) * (py - sy * ant_y))
            if h < r + ant_r and wp.abs(pz - zc) < r:
                antenna[i] = 1
        if pz <= r:                                     # court.landed
            kind[i] = 1
            land[i, 0] = px
            land[i, 1] = py
            t_land[i] = wp.float64(k + 1) * dt
            done = 1
        k = k + 1
    apex[i] = top


def flight(p, v, wind, max_s: float = 8.0) -> dict:
    """The ball alone (no robots) from p at v in wind (n, 3) to the sand, the match's 1 ms steps (module docstring)."""
    n = p.shape[0]
    dev = p.device
    f64, i32 = torch.float64, torch.int32
    out = {"kind": torch.zeros(n, dtype=i32, device=dev), "land": torch.zeros(n, 2, dtype=f64, device=dev),
           "t": torch.zeros(n, dtype=f64, device=dev), "apex": torch.zeros(n, dtype=f64, device=dev),
           "crosses": torch.zeros(n, dtype=i32, device=dev), "cross": torch.zeros(n, 3, dtype=f64, device=dev),
           "inside": torch.zeros(n, dtype=i32, device=dev), "under": torch.zeros(n, dtype=i32, device=dev),
           "antenna": torch.zeros(n, dtype=i32, device=dev), "net": torch.zeros(n, dtype=i32, device=dev)}
    if n == 0:
        return out
    pp, vv = p.to(f64).contiguous(), v.to(f64).contiguous()
    ww = torch.as_tensor(wind, dtype=f64, device=dev).expand(n, 3).contiguous()
    W = wp.from_torch
    if dev.type == "cuda":
        torch.cuda.current_stream(dev).synchronize()
    wp.launch(_flight_kernel, dim=n, device="cpu" if dev.type == "cpu" else f"cuda:{dev.index or 0}",
              inputs=[W(pp), W(vv), W(ww), int(round(max_s / C.dt)), C.dt, C.k_drag / C.m, C.g, C.r, C.net_top,
                      C.net_depth, C.net_half, C.net_t, C.e_net, C.eps, C.antenna_y, C.antenna_top, C.antenna_r],
              outputs=[W(out[k]) for k in ("kind", "land", "t", "apex", "crosses", "cross", "inside", "under",
                                           "antenna", "net")])
    wp.synchronize_device("cpu" if dev.type == "cpu" else f"cuda:{dev.index or 0}")
    return out


def mirror(x):
    """A point or velocity (..., 3) in the other half's frame (x, y -> -x, -y)."""
    return torch.cat([-x[..., :2], x[..., 2:]], -1)


class ShotSampler:
    """Incoming balls into the receiving half (module docstring); every range is a keyword argument."""

    def __init__(self, device="cpu", seed: int = 0):
        self.dev = torch.device(device)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))

    def _u(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=self.gen, device=self.dev, dtype=torch.float64)

    def winds(self, n: int, speed=(0.0, C.wind_max)):
        """wind.draw: horizontal, speed uniform in `speed`, direction uniform."""
        s, h = self._u(n, *speed), self._u(n, -math.pi, math.pi)
        return torch.stack([s * torch.cos(h), s * torch.sin(h), torch.zeros_like(s)], -1)

    def _aim(self, p, target, el_deg, speed):
        d = target - p[:, :2]
        az = torch.atan2(d[:, 1], d[:, 0])
        el = torch.deg2rad(el_deg)
        return torch.stack([speed * torch.cos(el) * torch.cos(az), speed * torch.cos(el) * torch.sin(az),
                            speed * torch.sin(el)], -1)

    def _good(self, f, net_margin, line_margin, flight_s, land_x=None, land_y=None):
        L = f["land"]
        lx = (-C.half_l + line_margin, -line_margin) if land_x is None else land_x
        ly = (-C.half_w + line_margin, C.half_w - line_margin) if land_y is None else land_y
        return (f["kind"] == LAND) & (f["crosses"] == 1) & (f["inside"] == 1) & (f["under"] == 0) & \
            (f["antenna"] == 0) & (f["net"] == 0) & (f["cross"][:, 2] - C.r >= C.net_top + net_margin) & \
            (L[:, 0] >= lx[0]) & (L[:, 0] <= lx[1]) & (L[:, 1] >= ly[0]) & (L[:, 1] <= ly[1]) & \
            (f["t"] >= flight_s[0]) & (f["t"] <= flight_s[1])

    def _keep(self, n, draw, to_side, rounds=60):
        out, got = [], 0
        for _ in range(rounds):
            p, v, w, ok, f = draw(max(4 * n, 4096))
            if bool(ok.any()):
                out.append((p[ok], v[ok], w[ok], {k: x[ok] for k, x in f.items()}))
                got += int(ok.sum())
            if got >= n:
                break
        if got < n:
            raise RuntimeError(f"ShotSampler: only {got} of {n} balls in {rounds} rounds; widen the ranges")
        P, V, Wn = (torch.cat([o[i] for o in out])[:n] for i in range(3))
        F = {k: torch.cat([o[3][k] for o in out])[:n] for k in out[0][3]}
        s = {"p": P, "v": V, "wind": Wn, "land": F["land"], "t": F["t"], "apex": F["apex"], "cross": F["cross"],
             "clearance": F["cross"][:, 2] - C.r - C.net_top}
        if to_side > 0:
            for k in ("p", "v", "wind", "cross"):
                s[k] = mirror(s[k])
            s["land"] = -s["land"]
        for k in ("p", "v", "wind"):
            s[k] = s[k].float()
        return s

    def serves(self, n: int, to_side: int = -1, behind=(0.05, 1.5), reach=(0.0, 0.8), hit_z=(0.7, 2.0),
               speed=(6.0, 18.0), elevation_deg=(0.0, 65.0), wind=None, net_margin: float = 0.0,
               line_margin: float = 0.0, flight_s=(0.4, 4.0), land_x=None, land_y=None) -> dict:
        """n legal services from the far service zone (12.4.3: the server behind the end line between the
        sidelines' extensions; its pelvis `behind` m beyond the line, the hit within `reach` m ahead of it, hit_z
        high), over the net inside the crossing space, into your court (8.3: the lines in). wind: (n, 3), or the
        speed range of winds() (default the match's)."""
        def draw(B):
            x = C.half_l + self._u(B, *behind) - self._u(B, *reach)
            p = torch.stack([x, self._u(B, -C.half_w, C.half_w), self._u(B, *hit_z)], -1)
            return self._shot(B, p, speed, elevation_deg, wind, net_margin, line_margin, flight_s, land_x, land_y)
        return self._keep(n, draw, to_side)

    def rally(self, n: int, to_side: int = -1, hit_x=(0.3, C.half_l), hit_y=(-C.half_w, C.half_w), hit_z=(0.6, 2.4),
              speed=(3.0, 18.0), elevation_deg=(-30.0, 70.0), wind=None, net_margin: float = 0.0,
              line_margin: float = 0.0, flight_s=(0.2, 4.0), land_x=None, land_y=None) -> dict:
        """n balls played over from the far half (hit at hit_x from the net, hit_y, hit_z): attacks, free balls and
        shots, into your court (land_x, land_y: a part of it, your frame, default all of it)."""
        def draw(B):
            p = torch.stack([self._u(B, *hit_x), self._u(B, *hit_y), self._u(B, *hit_z)], -1)
            return self._shot(B, p, speed, elevation_deg, wind, net_margin, line_margin, flight_s, land_x, land_y)
        return self._keep(n, draw, to_side)

    def _shot(self, B, p, speed, elevation_deg, wind, net_margin, line_margin, flight_s, land_x, land_y):
        lx = (-C.half_l, 0.0) if land_x is None else land_x
        ly = (-C.half_w, C.half_w) if land_y is None else land_y
        t = torch.stack([self._u(B, *lx), self._u(B, *ly)], -1)
        v = self._aim(p, t, self._u(B, *elevation_deg), self._u(B, *speed))
        if wind is None:
            w = self.winds(B)
        elif isinstance(wind, tuple):
            w = self.winds(B, wind)
        else:
            w = torch.as_tensor(wind, dtype=torch.float64, device=self.dev).expand(B, 3)
        f = flight(p, v, w)
        return p, v, w, self._good(f, net_margin, line_margin, flight_s, land_x, land_y), f

    def sample(self, n: int, serve_share: float, **kw) -> dict:
        """n balls, serve_share of them serves(), the rest rally() (kind 1 serve, 0 rally); kw: serve={...},
        rally={...} their arguments."""
        ns = int(round(n * serve_share))
        parts = []
        if ns:
            s = self.serves(ns, **kw.get("serve", {}))
            s["kind"] = torch.ones(ns, device=self.dev)
            parts.append(s)
        if n - ns:
            r = self.rally(n - ns, **kw.get("rally", {}))
            r["kind"] = torch.zeros(n - ns, device=self.dev)
            parts.append(r)
        out = {k: torch.cat([q[k] for q in parts]) for k in parts[0]}
        j = torch.randperm(n, generator=self.gen, device=self.dev)
        return {k: x[j] for k, x in out.items()}

    def from_arrays(self, p, v, wind=(0.0, 0.0, 0.0)) -> dict:
        """Your own launch states (e.g. balls seen in the practice service), flown: p, v (n, 3), wind (n, 3) or one."""
        P = torch.as_tensor(p, dtype=torch.float64, device=self.dev).reshape(-1, 3)
        V = torch.as_tensor(v, dtype=torch.float64, device=self.dev).reshape(-1, 3)
        Wn = torch.as_tensor(wind, dtype=torch.float64, device=self.dev).expand(len(P), 3)
        f = flight(P, V, Wn)
        return {"p": P.float(), "v": V.float(), "wind": Wn.float(), "land": f["land"], "t": f["t"], "apex": f["apex"],
                "cross": f["cross"], "clearance": f["cross"][:, 2] - C.r - C.net_top, "ok": self._good(
                    f, 0.0, 0.0, (0.0, 1e9), (-C.half_l, 0.0), (-C.half_w, C.half_w))}


__all__ = ["ShotSampler", "flight", "mirror", "AIR", "LAND"]
