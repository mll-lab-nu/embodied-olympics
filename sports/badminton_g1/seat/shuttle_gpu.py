"""shuttle_gpu: the match's shuttle on the GPU, batched with the official twin of your G1 (bodies/gpu/twin.py). An
optional Engineer tool: the twin alone is your robot without a shuttle; this module adds the shuttle, the net, the
court's lines and the racket's contact, each read from the simulator's own files (court.py: the flight, the lines,
the serve's rules; contact.py: the impact law), so the numbers are the match's.

Run it with the kit's Python (/opt/train/bin/python):

    import sys; sys.path[:0] = ["/opt/ro/lib", "/opt/robot/lib"]
    import shuttle_gpu as SG                       # torch first (the kit's import-order rule), then court / contact
    tw = SG.ShuttleTwin("/opt/robot/g1_badminton_robot_only.xml", "/opt/robot/g1_badminton_chain.json", num_envs=4096)
    shots = SG.ShotSampler(device=tw.dev, seed=0)
    s = shots.serves(4096, right=True)             # legal serves into your right service court (your frame)
    tw.reset(pos=..., yaw=SG.FACE)                 # your robots, e.g. at your stances, facing the net
    tw.launch(torch.arange(4096), s["p"], s["v"])  # the shuttles in flight towards you, your turn to hit
    st = tw.step(rows, kp=kp, kd=kd)               # one 10 ms control step of robots and shuttles
    tw.event, tw.hit, tw.ret                       # what happened (NONE / HIT / NET / LAND / BODY), the hit, the return

What runs as in the match (sports/badminton_g1/rally.py: Shuttle.substep, _check_hit, step_all), per world, in your
robot's own frame (your half y < 0, the net the plane y = 0):
  * the flight: a point mass under gravity and the shuttle's quadratic drag, court.SHUTTLE_DT (1 ms) semi-implicit
    Euler steps (court.sh_step), two per 2 ms physics step of the robot, after the robot's step;
  * the racket: the string plane of the twin's racket site (its x axis the face normal), interpolated between the
    robot's physics steps as the match does; a hit is the shuttle's centre crossing the plane between two shuttle steps
    inside the strings' oval (contact.HEAD_W across the face, contact.HEAD_H along the shaft: the site's y and z axes;
    contact.rim <= 1), while it is on your half and your turn; the racket's velocity at the
    contact point (J(point) qvel), the robot's effective mass there along the normal and along the slip (J M^-1 J',
    MuJoCo Warp's factorised mass matrix), contact.py's impact law (restitution falling off from the centre, Coulomb
    friction), the opposite impulse on the robot (qvel += M^-1 J' impulse), the shuttle leaving 2 mm off the face;
  * the net (court.net_cross: below the net top between the posts, or outside the posts), the floor (event LAND with
    the landing point), your robot's body (any collision geom but the racket, MuJoCo Warp's ray cast over the
    collision group, as the match's mj_ray: event BODY, the shuttle stops there; body_touch=False skips it);
  * the return: at the hit, the rest of its flight is flown at once (fly(): the same 1 ms steps, float64, in one Warp
    kernel) and judged by the court's lines (court.Court.in_court): tw.ret holds the landing point, the height over
    the net, the flight time and whether it is good (over the net, inside the far court's lines). The shuttle itself
    flies on in the twin (its own events follow) unless you end the episode.

What is not the match (parity: shuttle_parity.py; the numbers are in your task's instructions):
  * float32 for the robot and the in-twin flight (the return and fly() in float64); MuJoCo Warp instead of MuJoCo C:
    the racket's path agrees closely, single hits near the head's rim can come out differently;
  * one robot per world: the opponent is a launch state (ShotSampler, or a shot of another world); there is no referee,
    no score, no serve sequence and no camera image (your match program sees the shuttle only through its cameras).

The robot is the official twin's: the full G1, all 29 joints (legs, waist, arms) under the match's execution chain.

Cross-world state transfer: after a hit, tw.hit holds the shot's launch state (p_out, v_out: the shuttle leaving the face)
and its time (time: s on that world's clock, k x control_dt plus the shuttle steps); advance(p, v, n) flies states n
shuttle steps on (the twin's own flight), mirror(x) turns a point or velocity to the other half's frame, and
launch(ids, p, v, at_step=k) starts a shuttle in worlds ids at the beginning of their control step k. So the return of
one world can be the incoming shuttle of any world, at the time it reaches that world's half.

ShotSampler: incoming shots in your frame, flown with fly() and kept when they land where they should:
  * serves(n, right): from the server's spot (court.Court.spot mirrored to the far half; the serve's legal hit height
    court.SERVE_MAX_Z, upwards, Law 9.1), landing inside your service court (court.Court.in_service, lines in), over
    the net by net_margin;
  * rally(n): from anywhere on the far half at a G1's hitting heights, landing inside your half (land_x / land_y: any
    part of it, deep, short or wide);
  * sample(n, serve_share) mixes both in the share you give; from_arrays() takes launch states you give.
Every range (hit points, speeds, angles, landing areas) is an argument; the defaults cover the legal shots of a G1.
"""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.dirname(HERE), "/opt/robot/lib", os.path.abspath(os.path.join(HERE, "..", "..", ".."))):
    # the seat: court.py / contact.py next to this file (/opt/ro/lib), bodies.gpu in /opt/robot/lib; a checkout: the
    # sport directory (court.py, contact.py) and the repository root (bodies/gpu)
    if (os.path.isfile(os.path.join(_p, "court.py")) or os.path.isdir(os.path.join(_p, "bodies", "gpu"))) \
            and _p not in sys.path:
        sys.path.append(_p)

from bodies.gpu import twin as T  # noqa: E402  (torch, torch._dynamo, then warp / mujoco_warp: keep this first)

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

import contact as CT  # noqa: E402
import court as C  # noqa: E402

wp.init()

FACE = math.pi / 2                                  # your robot faces the net (+y) at this yaw
SITE = "hand_center"                                # the racket head's centre; its x axis = the face normal
NONE, HIT, NET, LAND, BODY = 0, 1, 2, 3, 4          # event codes
EVENTS = ("none", "hit", "net", "land", "body")
BODY_GROUP = 3                                      # the robot's collision geoms (the racket's geoms are group 2)
LEAVE_M = 0.002                                     # the shuttle leaves the face this far off it (rally._check_hit)


# ---------------------------------------------------------------------------------------------- flight
def sh_step(p: torch.Tensor, v: torch.Tensor, dt: float = C.SHUTTLE_DT):
    """court.sh_step on tensors (..., 3): one semi-implicit Euler step of gravity and quadratic drag."""
    c = C.K_DRAG * torch.linalg.vector_norm(v, dim=-1, keepdim=True) * dt
    v1 = v - c * v
    v1 = torch.cat([v1[..., :2], v1[..., 2:] - C.GRAV * dt], -1)
    return p + v1 * dt, v1


def net_cross(p: torch.Tensor, p1: torch.Tensor, court: C.Court = C.COURT):
    """court.net_cross on tensors: (fault, x, z, outside) for the steps p -> p1 that cross the net plane y = 0 and do
    not pass over the net (below the top between the posts, or outside the posts)."""
    y0, y1 = p[..., 1], p1[..., 1]
    cross = ((y0 > 0) != (y1 > 0)) & (y0 != y1)
    f = y0 / torch.where(cross, y0 - y1, torch.ones_like(y0))
    z = p[..., 2] + f * (p1[..., 2] - p[..., 2])
    x = p[..., 0] + f * (p1[..., 0] - p[..., 0])
    outside = cross & (x.abs() > court.POST_X)
    fault = cross & (outside | (z < court.NET_TOP))
    return fault, x, z, outside


@wp.kernel
def _fly_kernel(p0: wp.array2d(dtype=wp.float64), v0: wp.array2d(dtype=wp.float64), active: wp.array(dtype=wp.int32),
                n_max: int, dt: wp.float64, k_drag: wp.float64, grav: wp.float64, post_x: wp.float64,
                net_top: wp.float64, z_through: wp.array(dtype=wp.float64),
                kind: wp.array(dtype=wp.int32), end: wp.array2d(dtype=wp.float64), t_end: wp.array(dtype=wp.float64),
                z_net: wp.array(dtype=wp.float64), x_net: wp.array(dtype=wp.float64), apex: wp.array(dtype=wp.float64),
                through: wp.array2d(dtype=wp.float64), t_through: wp.array(dtype=wp.float64)):
    i = wp.tid()
    zero = wp.float64(0.0)
    kind[i] = 0
    t_end[i] = wp.float64(-1.0)
    z_net[i] = wp.float64(-1.0)
    x_net[i] = zero
    t_through[i] = wp.float64(-1.0)
    if active[i] == 0:
        return
    px = p0[i, 0]
    py = p0[i, 1]
    pz = p0[i, 2]
    vx = v0[i, 0]
    vy = v0[i, 1]
    vz = v0[i, 2]
    top = pz
    zt = z_through[i]
    got = int(0)
    done = int(0)
    k = int(0)
    while k < n_max and done == 0:
        c = k_drag * wp.sqrt(vx * vx + vy * vy + vz * vz) * dt
        vx = vx - c * vx
        vy = vy - c * vy
        vz = vz - grav * dt - c * vz
        qx = px + vx * dt
        qy = py + vy * dt
        qz = pz + vz * dt
        if got == 0 and vz < zero and pz > zt and qz <= zt:                 # coming down through z_through
            f = (pz - zt) / (pz - qz)
            through[i, 0] = px + f * (qx - px)
            through[i, 1] = py + f * (qy - py)
            through[i, 2] = zt
            t_through[i] = (wp.float64(k) + f) * dt
            got = 1
        if ((py > zero and qy <= zero) or (py <= zero and qy > zero)) and py != qy:   # the net plane
            f = py / (py - qy)
            xz = pz + f * (qz - pz)
            xx = px + f * (qx - px)
            z_net[i] = xz
            x_net[i] = xx
            if wp.abs(xx) > post_x or xz < net_top:                           # court.net_cross: a fault
                kind[i] = 2
                end[i, 0] = xx
                end[i, 1] = zero
                end[i, 2] = xz
                t_end[i] = wp.float64(k + 1) * dt
                done = 1
        if done == 0 and qz <= zero:                                          # the floor (rally.Shuttle.substep)
            f = wp.float64(1.0)
            if pz != qz:
                f = pz / (pz - qz)
            kind[i] = 3
            end[i, 0] = px + f * (qx - px)
            end[i, 1] = py + f * (qy - py)
            end[i, 2] = zero
            t_end[i] = (wp.float64(k) + f) * dt
            done = 1
        px = qx
        py = qy
        pz = qz
        top = wp.max(top, pz)
        k = k + 1
    apex[i] = top


def fly(p: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None, z_through=None, max_s: float = 8.0,
        court: C.Court = C.COURT, stream=None) -> dict:
    """The shuttle-only flight of every (p, v) (N, 3) to the floor or the net, in court.SHUTTLE_DT steps (float64; one
    Warp kernel, a thread per shuttle), as court.predict and the match's flight: kind (LAND / NET, NONE if still in the
    air after max_s or not in mask), end (the landing point, or where it met the net), t (s), z_net (its height in
    the net plane, -1 if it never crossed), x_net, apex; with z_through (a height, or one per shuttle): through (the
    point where it first comes down through that height) and t_through (s; -1 if it does not)."""
    N = p.shape[0]
    dev = p.device
    f64 = torch.float64
    act = torch.ones(N, dtype=torch.int32, device=dev) if mask is None else mask.to(torch.int32)
    zt = torch.full((N,), -1e9, dtype=f64, device=dev) if z_through is None else \
        torch.as_tensor(z_through, dtype=f64, device=dev).expand(N).contiguous()
    out = {"kind": torch.zeros(N, dtype=torch.int32, device=dev), "end": torch.zeros(N, 3, dtype=f64, device=dev),
           "t": torch.zeros(N, dtype=f64, device=dev), "z_net": torch.zeros(N, dtype=f64, device=dev),
           "x_net": torch.zeros(N, dtype=f64, device=dev), "apex": torch.zeros(N, dtype=f64, device=dev),
           "through": torch.zeros(N, 3, dtype=f64, device=dev), "t_through": torch.zeros(N, dtype=f64, device=dev)}
    if N == 0:
        return out
    pp, vv = p.to(f64).contiguous(), v.to(f64).contiguous()
    W = lambda x: wp.from_torch(x)  # noqa: E731
    with _torch_stream(dev, stream):
        wp.launch(_fly_kernel, dim=N, device=_wp_device(dev),
                  inputs=[W(pp), W(vv), W(act), int(round(max_s / C.SHUTTLE_DT)), float(C.SHUTTLE_DT), float(C.K_DRAG),
                          float(C.GRAV), float(court.POST_X), float(court.NET_TOP), W(zt)],
                  outputs=[W(out["kind"]), W(out["end"]), W(out["t"]), W(out["z_net"]), W(out["x_net"]),
                           W(out["apex"]), W(out["through"]), W(out["t_through"])])
    return out


def _wp_device(dev: torch.device) -> str:
    return "cpu" if dev.type == "cpu" else f"cuda:{dev.index or 0}"


class _torch_stream:
    """Warp's launch ordered with torch: on a given Warp stream (a twin's own, which its torch work also runs on), or,
    without one, after torch's current stream has finished and synchronised before torch reads the results."""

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


def judge(kind: torch.Tensor, end: torch.Tensor, court: C.Court = C.COURT, far: bool = True) -> torch.Tensor:
    """A flight's end in the court: True where it lands inside the far half's lines (far=True: a return of yours,
    court.Court.in_court(x, y, +1)) or your own half's (far=False: |x| <= X, -Y <= y < 0). Lines are in."""
    x, y = end[:, 0], end[:, 1]
    inx = x.abs() <= court.X
    iny = ((y > 0) & (y <= court.Y)) if far else ((y < 0) & (y >= -court.Y))
    return (kind == LAND) & inx & iny


def mirror(x: torch.Tensor) -> torch.Tensor:
    """court.mirror on tensors (..., 3): a point or velocity from one half's frame to the other's (180 degrees about z)."""
    return torch.cat([-x[..., :2], x[..., 2:]], -1)


def advance(p: torch.Tensor, v: torch.Tensor, n) -> tuple[torch.Tensor, torch.Tensor]:
    """States (N, 3) flown n shuttle steps on (an int, or one per state), as the twin flies them (sh_step; nothing
    stops them: check the net and the floor yourself, e.g. with fly())."""
    n = torch.as_tensor(n, device=p.device).long().expand(p.shape[0])
    for i in range(int(n.max().item()) if len(n) else 0):
        p1, v1 = sh_step(p, v)
        go = (i < n)[:, None]
        p, v = torch.where(go, p1, p), torch.where(go, v1, v)
    return p, v


# ---------------------------------------------------------------------------------------------- incoming shots
class ShotSampler:
    """Incoming shots in your robot's frame (your half y < 0): launch states (p, v) of the opponent's hits, flown with
    fly() and kept when they land where they should. Ranges are keyword arguments (module docstring)."""

    def __init__(self, court: C.Court = C.COURT, device="cpu", seed: int = 0):
        self.court = court
        self.dev = torch.device(device)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))

    def _u(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=self.gen, device=self.dev, dtype=torch.float64)

    def _aim(self, p, target, el_deg, speed):
        d = target[:, :2] - p[:, :2]
        az = torch.atan2(d[:, 1], d[:, 0])
        el = torch.deg2rad(el_deg)
        return torch.stack([speed * torch.cos(el) * torch.cos(az), speed * torch.cos(el) * torch.sin(az),
                            speed * torch.sin(el)], -1)

    def _keep(self, n, draw, max_rounds=60):
        out, got = [], 0
        for _ in range(max_rounds):
            p, v, ok, extra = draw(max(4 * n, 4096))
            if ok.any():
                out.append((p[ok], v[ok], {k: x[ok] for k, x in extra.items()}))
                got += int(ok.sum())
            if got >= n:
                break
        if got < n:
            raise RuntimeError(f"ShotSampler: only {got} of {n} shots in {max_rounds} rounds; widen the ranges")
        P = torch.cat([o[0] for o in out])[:n]
        V = torch.cat([o[1] for o in out])[:n]
        X = {k: torch.cat([o[2][k] for o in out])[:n] for k in out[0][2]}
        return {"p": P.float(), "v": V.float(), **X}

    def serves(self, n: int, right: bool | None = None, hit_z=(0.6, C.SERVE_MAX_Z - 0.01), reach=(0.25, 0.85),
               speed=(3.0, 10.0), elevation_deg=(5.0, 75.0), net_margin: float = 0.02, line_margin: float = 0.0,
               flight_s=(0.4, 3.0)) -> dict:
        """n legal serves into your service court (right: your right court x >= 0, left x <= 0, None: either): the
        server's pelvis at its spot (court.Court.spot of the diagonal court, mirrored to the far half), its hit within
        `reach` (m, horizontally) of the pelvis on its half and hit_z high (Law 9.1.6: <= SERVE_MAX_Z), the shuttle
        going up (Law 9.1), over the net by net_margin, landing inside your service court line_margin inside the
        lines (court.Court.in_service, lines in). Returns p, v (n, 3) float32, right (bool), land (n, 3), t (s)."""
        c = self.court

        def draw(B):
            r = (torch.rand(B, generator=self.gen, device=self.dev) < 0.5) if right is None else \
                torch.full((B,), bool(right), device=self.dev)
            spot_r, spot_l = (torch.as_tensor(C.mirror(c.spot(s)), dtype=torch.float64, device=self.dev)
                              for s in (True, False))
            pel = torch.where(r[:, None], spot_r, spot_l)              # the server's pelvis, your frame (y > 0)
            ang = self._u(B, 0.0, 2 * math.pi)
            rad = torch.sqrt(self._u(B, reach[0] ** 2, reach[1] ** 2))
            p = torch.stack([pel[:, 0] + rad * torch.cos(ang), pel[:, 1] + rad * torch.sin(ang),
                             self._u(B, *hit_z)], -1)
            on_half = p[:, 1] >= 0.5                                    # the server's toss rule: its half, y <= -0.5
            tx = torch.where(r, self._u(B, line_margin, c.X - line_margin), self._u(B, -c.X + line_margin,
                                                                                      -line_margin))
            ty = self._u(B, -c.Y + line_margin, -c.SHORT - line_margin)
            v = self._aim(p, torch.stack([tx, ty], -1), self._u(B, *elevation_deg), self._u(B, *speed))
            f = fly(p, v, court=c)
            e = f["end"]
            ins = torch.where(r, (e[:, 0] >= line_margin) & (e[:, 0] <= c.X - line_margin),
                              (e[:, 0] <= -line_margin) & (e[:, 0] >= -c.X + line_margin)) & \
                (e[:, 1] >= -c.Y + line_margin) & (e[:, 1] <= -c.SHORT - line_margin)
            ok = on_half & (f["kind"] == LAND) & ins & (f["z_net"] >= c.NET_TOP + net_margin) & (v[:, 2] > 0) & \
                (f["t"] >= flight_s[0]) & (f["t"] <= flight_s[1])
            return p, v, ok, {"right": r, "land": e, "t": f["t"]}
        return self._keep(n, draw)

    def rally(self, n: int, hit_z=(0.5, 1.9), speed=(3.0, 12.0), elevation_deg=(-15.0, 70.0),
              net_margin: float = 0.02, flight_s=(0.3, 3.0), land_x=None, land_y=None) -> dict:
        """n rally shots: hit from anywhere on the far half (inside its lines, beyond 0.3 m from the net) hit_z high,
        over the net between the posts by net_margin, landing inside your half (lines in), within land_x (default
        the side lines) and land_y (your frame, default -Y..-0.05: the back line to the net). Same keys as serves()."""
        c = self.court
        lx = (-c.X, c.X) if land_x is None else land_x
        ly = (-c.Y, -0.05) if land_y is None else land_y

        def draw(B):
            p = torch.stack([self._u(B, -c.X, c.X), self._u(B, 0.3, c.Y), self._u(B, *hit_z)], -1)
            t = torch.stack([self._u(B, *lx), self._u(B, *ly)], -1)
            v = self._aim(p, t, self._u(B, *elevation_deg), self._u(B, *speed))
            f = fly(p, v, court=c)
            e = f["end"]
            ok = judge(f["kind"], e, c, far=False) & (f["z_net"] >= c.NET_TOP + net_margin) & \
                (e[:, 0] >= lx[0]) & (e[:, 0] <= lx[1]) & (e[:, 1] >= ly[0]) & (e[:, 1] <= ly[1]) & \
                (f["t"] >= flight_s[0]) & (f["t"] <= flight_s[1])
            return p, v, ok, {"right": e[:, 0] >= 0, "land": e, "t": f["t"]}
        return self._keep(n, draw)

    def sample(self, n: int, serve_share: float, **kw) -> dict:
        """n shots, the share serve_share of them serves(), the rest rally() (kind: 1 serve, 0 rally); kw: serve={...},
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

    @staticmethod
    def from_arrays(p, v, device="cpu") -> dict:
        """Your own launch states (e.g. hits seen in the practice world), as a bank: p, v (n, 3), your frame."""
        P = torch.as_tensor(np.asarray(p, float), dtype=torch.float32, device=device)
        V = torch.as_tensor(np.asarray(v, float), dtype=torch.float32, device=device)
        f = fly(P, V)
        return {"p": P, "v": V, "land": f["end"], "t": f["t"], "right": f["end"][:, 0] >= 0}


# ---------------------------------------------------------------------------------------------- the twin
class ShuttleTwin(T.GpuTwin):
    """GpuTwin with the match's shuttle in every world (module docstring). Extra arguments: site (the racket head's
    site, default the sport's), body_touch (the shuttle stops on your robot's body, default True), court.

    launch(ids, p, v, turn=True, at_step=None): shuttles in flight from p, v ((k, 3), your frame), your turn to hit
    them (rally: the referee's turn; False: they only fly); now, or at the beginning of control step at_step of those
    worlds (an int or one per world; tw.k counts each world's control steps). After each step():
      event (N,) the last event of each world's shuttle (NONE / HIT / NET / LAND / BODY), event_step its control step,
        event_time its time since the launch (s, in shuttle steps), end_pos where the flight ended;
      live (N,) in flight; turn (N,) yours to hit; shuttle_pos / shuttle_vel (N, 3);
      hit: dict of the last hit per world (pos, v_in, v_out, head_vel, normal, offcentre, m_eff, approach, e, step,
        p_out: where the shuttle leaves the face, time: the time of (p_out, v_out) on that world's clock, s);
      ret: the hit's return flown to its end (kind, end, t, z_net, good: over the net and inside the far court);
      d_min (N,) the closest the racket head's centre has come to the shuttle since the launch (m), d_min_step the
        control step of it;
      hit_now / ended_now (N,) bool: this control step's hits and flight ends."""

    def __init__(self, model, chain, num_envs: int = 1024, device: str = "cuda:0", site: str = SITE,
                 body_touch: bool = True, court: C.Court = C.COURT, **kw):
        self._ready = False
        super().__init__(model, chain, num_envs=num_envs, device=device, **kw)
        m, dev, N = self.m, self.dev, self.n_envs
        self.court = court
        self.body_touch = bool(body_touch)
        self.site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, self.prefix + site)
        if self.site_id < 0:
            raise KeyError(site)
        self.rk_body = int(m.site_bodyid[self.site_id])
        chain_bodies = set()
        b = self.rk_body
        while b > 0:
            chain_bodies.add(b)
            b = int(m.body_parentid[b])
        self.dof_mask = torch.as_tensor([int(m.dof_bodyid[j]) in chain_bodies for j in range(m.nv)], device=dev)
        self.rk_root = int(m.body_rootid[self.rk_body])
        self.per_sub = int(round(self.c.physics_dt / C.SHUTTLE_DT))
        if abs(self.per_sub * C.SHUTTLE_DT - self.c.physics_dt) > 1e-12:
            raise ValueError("the robot's physics step must be whole shuttle steps")
        t = wp.to_torch
        d = self.wd
        self.site_xmat = t(d.site_xmat)
        self.cdof, self.subtree_com = t(d.cdof), t(d.subtree_com)
        f32, z3 = torch.float32, lambda: torch.zeros(N, 3, device=dev)  # noqa: E731
        self.shuttle_pos, self.shuttle_vel = z3(), z3()
        self.live = torch.zeros(N, dtype=torch.bool, device=dev)
        self.turn = torch.zeros(N, dtype=torch.bool, device=dev)
        self.event = torch.zeros(N, dtype=torch.int32, device=dev)
        self.event_step = torch.zeros(N, dtype=torch.long, device=dev)
        self.event_time = torch.zeros(N, device=dev)
        self.flight_steps = torch.zeros(N, dtype=torch.long, device=dev)
        self.end_pos = z3()
        self.hit = {k: z3() for k in ("pos", "v_in", "v_out", "head_vel", "normal")}
        self.hit.update({k: torch.zeros(N, device=dev) for k in ("offcentre", "rim", "m_eff", "approach", "e")})
        self.hit["step"] = torch.zeros(N, dtype=torch.long, device=dev)
        self.hit["p_out"] = z3()
        self.hit["time"] = torch.zeros(N, dtype=torch.float64, device=dev)
        self._sub_i = 0                                                # physics steps done in this control step
        self._part = 0
        self._pend = torch.zeros(N, dtype=torch.bool, device=dev)      # launches waiting for their control step
        self._pend_k = torch.zeros(N, dtype=torch.long, device=dev)
        self._pend_p, self._pend_v = z3(), z3()
        self._pend_turn = torch.zeros(N, dtype=torch.bool, device=dev)
        self.ret = {"kind": torch.zeros(N, dtype=torch.int32, device=dev), "end": z3(), "t": torch.zeros(N, device=dev),
                    "z_net": torch.zeros(N, device=dev), "good": torch.zeros(N, dtype=torch.bool, device=dev)}
        self.d_min = torch.full((N,), 9.0, device=dev)
        self.d_min_step = torch.zeros(N, dtype=torch.long, device=dev)
        self.hit_now = torch.zeros(N, dtype=torch.bool, device=dev)
        self.ended_now = torch.zeros(N, dtype=torch.bool, device=dev)
        # the racket at the last shuttle step (prev) and at the end of the last physics step (rk), per world
        self._prev_c, self._prev_n, self._prev_s, self._prev_h = z3(), z3(), z3(), z3()
        self._prev_ok = torch.zeros(N, dtype=torch.bool, device=dev)
        self._rk_c, self._rk_n, self._rk_h = z3(), z3(), z3()
        self._rk_ok = torch.zeros(N, dtype=torch.bool, device=dev)
        self._grp = wp.types.vector(6, wp.float32)(*[1.0 if g == BODY_GROUP else 0.0 for g in range(6)])
        if self.body_touch:
            with wp.ScopedDevice(self.wp_device):
                self._ray_p = wp.zeros((N, 1), dtype=wp.vec3f)
                self._ray_v = wp.zeros((N, 1), dtype=wp.vec3f)
                self._ray_d = wp.zeros((N, 1), dtype=wp.float32)
                self._ray_g = wp.zeros((N, 1), dtype=wp.int32)
                self._ray_nrm = wp.zeros((N, 1), dtype=wp.vec3f)
                self._ray_ex = wp.array(np.full(1, -1, np.int32), dtype=wp.int32)
            self._ray_pt, self._ray_vt = t(self._ray_p).view(N, 3), t(self._ray_v).view(N, 3)
            self._ray_dt, self._ray_gt = t(self._ray_d).view(N), t(self._ray_g).view(N)
        with wp.ScopedDevice(self.wp_device):
            self._mx = wp.zeros((N, m.nv), dtype=wp.float32)
            self._my = wp.zeros((N, m.nv), dtype=wp.float32)
        self._mxt, self._myt = t(self._mx), t(self._my)
        del f32
        self._ready = True

    # ------------------------------------------------------------------ shuttles
    def launch(self, ids, p, v, turn=True, at_step=None):
        """Shuttles of worlds ids in flight from p, v ((k, 3) or (3,), your frame); turn: yours to hit; at_step: at the
        beginning of that control step of each world (default now)."""
        ids = torch.as_tensor(ids, device=self.dev).long().reshape(-1)
        k = len(ids)
        if at_step is not None:
            with self._in():
                self._pend[ids] = True
                self._pend_k[ids] = torch.as_tensor(at_step, device=self.dev).long().expand(k)
                self._pend_p[ids] = torch.as_tensor(p, dtype=torch.float32, device=self.dev).expand(k, 3)
                self._pend_v[ids] = torch.as_tensor(v, dtype=torch.float32, device=self.dev).expand(k, 3)
                self._pend_turn[ids] = torch.as_tensor(turn, device=self.dev).expand(k)
            self._out()
            return
        with self._in():
            self.shuttle_pos[ids] = torch.as_tensor(p, dtype=torch.float32, device=self.dev).expand(k, 3)
            self.shuttle_vel[ids] = torch.as_tensor(v, dtype=torch.float32, device=self.dev).expand(k, 3)
            self.live[ids] = True
            self.turn[ids] = torch.as_tensor(turn, device=self.dev).expand(k) if not isinstance(turn, bool) else turn
            self.event[ids] = NONE
            self.event_step[ids] = self.k[ids]
            self.event_time[ids] = 0.0
            self.flight_steps[ids] = 0
            self.ret["kind"][ids] = NONE
            self.ret["good"][ids] = False
            self.d_min[ids] = 9.0
            self._prev_ok[ids] = False
            self._rk_ok[ids] = False
        self._out()

    def clear(self, ids=None):
        """No shuttle in worlds ids (default all)."""
        ids = torch.arange(self.n_envs, device=self.dev) if ids is None else \
            torch.as_tensor(ids, device=self.dev).long().reshape(-1)
        self.live[ids] = False
        self.turn[ids] = False
        self._pend[ids] = False
        self._prev_ok[ids] = False
        self._rk_ok[ids] = False
        self.shuttle_pos[ids] = torch.tensor([0.0, 0.0, -5.0], device=self.dev)
        self.shuttle_vel[ids] = 0.0

    def reset(self, env_ids=None, **kw) -> dict:
        st = super().reset(env_ids=env_ids, **kw)
        if getattr(self, "_ready", False):
            self.clear(env_ids)
            self.event[env_ids if env_ids is not None else slice(None)] = NONE
        return st

    def step(self, rows, n: int = 1, qd=None, tau=None, kp=None, kd=None) -> dict:
        self.hit_now.zero_()
        self.ended_now.zero_()
        st = super().step(rows, n=n, qd=qd, tau=tau, kp=kp, kd=kd)
        st = dict(st)
        st.update(shuttle_pos=self.shuttle_pos, shuttle_vel=self.shuttle_vel, live=self.live, event=self.event)
        return st

    def racket(self):
        """(head centre, face normal) per world, as the match reads them after a physics step."""
        c = self.site_xpos[:, self.site_id].float().clone()
        n = self.site_xmat[:, self.site_id].reshape(self.n_envs, 3, 3)[:, :, 0].float().clone()
        return c, n / torch.linalg.vector_norm(n, dim=-1, keepdim=True).clamp_min(1e-9)

    def racket_face(self):
        """(head centre, face normal, shaft axis) per world: the string plane's frame (the site's x and z axes)."""
        c, n = self.racket()
        h = self.site_xmat[:, self.site_id].reshape(self.n_envs, 3, 3)[:, :, 2].float().clone()
        return c, n, h / torch.linalg.vector_norm(h, dim=-1, keepdim=True).clamp_min(1e-9)

    def point_jacobian(self, point):
        """(N, nv, 3): the racket's translational Jacobian at a world point fixed to it (MuJoCo's mj_jac on the racket's
        body: cdof's linear part plus its angular part x the offset from the root's subtree centre of mass)."""
        cd = self.cdof.float()                                         # (N, nv, 6): angular, linear
        r = point - self.subtree_com[:, self.rk_root].float()          # (N, 3)
        J = cd[..., 3:] + torch.cross(cd[..., :3], r[:, None, :].expand_as(cd[..., :3]), dim=-1)
        return J * self.dof_mask[None, :, None]

    def _minv(self, *ys):
        """M^-1 y per world for each y (N, nv): MuJoCo Warp's mass matrix of this physics step's positions (the one
        the match's mj_solveM uses after its step), factorised once."""
        out = []
        with wp.ScopedDevice(self.wp_device):
            mjw.factor_m(self.wm, self.wd)
            for y in ys:
                self._myt.copy_(y)
                mjw.solve_m(self.wm, self.wd, self._mx, self._my)
                out.append(self._mxt.clone())
        return out

    def _phys(self):
        if self._ready and self._sub_i == 0 and bool(self._pend.any()):          # launches due at this control step
            due = self._pend & (self._pend_k <= self.k)
            if bool(due.any()):
                ids = due.nonzero().flatten()
                self._pend[ids] = False
                self.launch(ids, self._pend_p[ids], self._pend_v[ids], self._pend_turn[ids])
        super()._phys()
        self._sub_i += 1
        if self._ready:
            for part in range(1, self.per_sub + 1):
                self._part = part
                self._substep(part, self.per_sub)
        if self._sub_i == self.sub:
            self._sub_i = 0

    def _substep(self, part: int, parts: int):
        """rally.Shuttle.substep for every world: the hit check (your turn, the shuttle on your half), then one flight
        step with the body, the net and the floor."""
        live = self.live
        c, n, h = self.racket_face()
        if part == parts:
            rk_c, rk_n, rk_h, rk_ok = c, n, h, live
        else:
            f = part / parts
            ci = self._rk_c + f * (c - self._rk_c)
            ni = self._rk_n + f * (n - self._rk_n)
            ni = ni / torch.linalg.vector_norm(ni, dim=-1, keepdim=True).clamp_min(1e-9)
            hi = self._rk_h + f * (h - self._rk_h)
            c = torch.where(self._rk_ok[:, None], ci, c)
            n = torch.where(self._rk_ok[:, None], ni, n)
            h = torch.where(self._rk_ok[:, None], hi, h)
        sp, sv = self.shuttle_pos, self.shuttle_vel
        turn = live & self.turn
        # d_min: the closest the racket head's centre has come to the shuttle since its launch (a measurement)
        d = torch.linalg.vector_norm(sp - c, dim=-1)
        closer = turn & (d < self.d_min) & (sp[:, 1] < 0.2)
        self.d_min = torch.where(closer, d, self.d_min)
        self.d_min_step = torch.where(closer, self.k, self.d_min_step)
        check = turn & self._prev_ok & (sp[:, 1] < 0.0)
        if bool(check.any()):
            self._check_hit(check, c, n, sp, sv, h)
        turn = live & self.turn
        self._prev_c = torch.where(turn[:, None], c, self._prev_c)
        self._prev_n = torch.where(turn[:, None], n, self._prev_n)
        self._prev_h = torch.where(turn[:, None], h, self._prev_h)
        self._prev_s = torch.where(turn[:, None], self.shuttle_pos, self._prev_s)
        self._prev_ok = turn
        if part == parts:
            self._rk_c, self._rk_n, self._rk_h, self._rk_ok = rk_c, rk_n, rk_h, rk_ok & self.turn
        # the flight step
        self.flight_steps = self.flight_steps + self.live.long()
        sp, sv = self.shuttle_pos, self.shuttle_vel
        p1, v1 = sh_step(sp, sv)
        ended = torch.zeros_like(live)
        if self.body_touch:
            self._ray_pt.copy_(sp)
            self._ray_vt.copy_(p1 - sp)
            with wp.ScopedDevice(self.wp_device):
                mjw.rays(self.wm, self.wd, self._ray_p, self._ray_v, self._grp, True, self._ray_ex, self._ray_d,
                         self._ray_g, self._ray_nrm)
            fr = self._ray_dt
            body = live & (fr >= 0.0) & (fr <= 1.0) & (self._ray_gt >= 0)
            if bool(body.any()):
                q = sp + fr.clamp(0.0, 1.0)[:, None] * (p1 - sp)
                self._end(body, BODY, q)
                ended = ended | body
        live = self.live & ~ended
        fault, x, z, outside = net_cross(sp, p1, self.court)
        net = live & fault
        self._end(net, NET, torch.stack([x, torch.zeros_like(x), z], -1))
        live = live & ~net
        land = live & (p1[:, 2] <= 0.0)
        dz = sp[:, 2] - p1[:, 2]
        fl = torch.where(dz != 0, sp[:, 2] / torch.where(dz != 0, dz, torch.ones_like(dz)), torch.ones_like(dz))
        lp = sp + fl[:, None] * (p1 - sp)
        self._end(land, LAND, torch.cat([lp[:, :2], torch.zeros_like(lp[:, :1])], -1))
        live = live & ~land
        self.shuttle_pos = torch.where(live[:, None], p1, self.shuttle_pos)
        self.shuttle_vel = torch.where(live[:, None], v1, self.shuttle_vel)

    def _end(self, mask, kind, pos):
        self.live = self.live & ~mask
        self.turn = self.turn & ~mask
        self.event = torch.where(mask, torch.full_like(self.event, kind), self.event)
        self.event_step = torch.where(mask, self.k, self.event_step)
        self.event_time = torch.where(mask, self.flight_steps.float() * C.SHUTTLE_DT, self.event_time)
        self.end_pos = torch.where(mask[:, None], pos.float(), self.end_pos)
        stop = mask[:, None]
        self.shuttle_pos = torch.where(stop, pos.float(), self.shuttle_pos)
        self.shuttle_vel = torch.where(stop, torch.zeros_like(self.shuttle_vel), self.shuttle_vel)
        self.ended_now = self.ended_now | mask

    def _check_hit(self, check, c, n, sp, sv, h):
        """rally.Shuttle._check_hit for the worlds in check."""
        cp, npv, spp, hp = self._prev_c, self._prev_n, self._prev_s, self._prev_h
        s0 = ((spp - cp) * npv).sum(-1)
        s1 = ((sp - c) * n).sum(-1)
        cross = check & (s0 * s1 <= 0) & ~((s0 == 0) & (s1 == 0))
        if not bool(cross.any()):
            return
        den = s0 - s1
        f = torch.where(den != 0, s0 / torch.where(den != 0, den, torch.ones_like(den)), torch.zeros_like(den))[:, None]
        pc = cp + f * (c - cp)
        ps = spp + f * (sp - spp)
        nn = npv + f * (n - npv)
        nn = nn / torch.linalg.vector_norm(nn, dim=-1, keepdim=True).clamp_min(1e-9)
        r = ps - pc
        rp = r - (r * nn).sum(-1, keepdim=True) * nn                   # the contact in the string plane
        off = torch.linalg.vector_norm(rp, dim=-1)
        hh = hp + f * (h - hp)                                         # the shaft's axis in that plane, and across
        hh = hh - (hh * nn).sum(-1, keepdim=True) * nn
        hh = hh / torch.linalg.vector_norm(hh, dim=-1, keepdim=True).clamp_min(1e-9)
        ww = torch.cross(nn, hh, dim=-1)
        rho = torch.sqrt(((rp * ww).sum(-1) / CT.HEAD_W) ** 2 + ((rp * hh).sum(-1) / CT.HEAD_H) ** 2)   # contact.rim
        cand = cross & (rho <= 1.0)
        if not bool(cand.any()):
            return
        J = self.point_jacobian(ps)                                    # (N, nv, 3)
        qv = self.qvel.float()
        v_head = (J * qv[..., None]).sum(1)
        v_in = sv
        rel = v_head - v_in
        n_out = torch.where(((rel * nn).sum(-1, keepdim=True) >= 0), nn, -nn)
        u = (rel * n_out).sum(-1)
        cand = cand & (u > 0)
        if not bool(cand.any()):
            return
        slip_rel = rel - u[:, None] * n_out                            # the head's slip along the face, rel. shuttle
        s = torch.linalg.vector_norm(slip_rel, dim=-1)
        t_hat = slip_rel / s.clamp_min(1e-9)[:, None]
        yn = (J * n_out[:, None, :]).sum(-1)                           # J' n   (N, nv)
        yt = (J * t_hat[:, None, :]).sum(-1)
        xn, xt = self._minv(yn, yt)
        m_n = 1.0 / (yn * xn).sum(-1).clamp_min(1e-12)
        m_t = torch.where(s > 1e-9, 1.0 / (yt * xt).sum(-1).clamp_min(1e-12), m_n)
        e = CT.E_CENTRE * (1.0 - CT.E_EDGE_LOSS * rho.clamp(max=1.0) ** 2)
        mu_n = 1.0 / (1.0 / CT.M_SHUTTLE + 1.0 / m_n)
        jn = (1.0 + e) * mu_n * u
        mu_t = 1.0 / (1.0 / CT.M_SHUTTLE + 1.0 / m_t)
        jt = torch.where(s > 1e-9, torch.minimum(mu_t * s, CT.MU * jn), torch.zeros_like(s))
        imp = jn[:, None] * n_out + jt[:, None] * t_hat               # the friction drags the shuttle along the slip
        v_out = v_in + imp / CT.M_SHUTTLE
        # the robot gets the opposite impulse: qvel -= M^-1 J' imp
        dq = -(jn[:, None] * xn + jt[:, None] * xt)
        hit = cand
        self.qvel[:] = torch.where(hit[:, None], self.qvel + dq.to(self.qvel.dtype), self.qvel)
        p_new = ps + n_out * LEAVE_M
        self.shuttle_pos = torch.where(hit[:, None], p_new, self.shuttle_pos)
        self.shuttle_vel = torch.where(hit[:, None], v_out, self.shuttle_vel)
        self.turn = self.turn & ~hit
        self._prev_ok = self._prev_ok & ~hit
        self._rk_ok = self._rk_ok & ~hit
        H = self.hit
        for k_, val in (("pos", ps), ("v_in", v_in), ("v_out", v_out), ("head_vel", v_head), ("normal", n_out)):
            H[k_] = torch.where(hit[:, None], val, H[k_])
        for k_, val in (("offcentre", off), ("rim", rho), ("m_eff", m_n), ("approach", u), ("e", e)):
            H[k_] = torch.where(hit, val, H[k_])
        H["step"] = torch.where(hit, self.k, H["step"])
        H["p_out"] = torch.where(hit[:, None], p_new, H["p_out"])
        t_hit = self.k.double() * self.c.control_dt + ((self._sub_i - 1) * self.per_sub + self._part - 1) * C.SHUTTLE_DT
        H["time"] = torch.where(hit, t_hit, H["time"])
        self.event = torch.where(hit, torch.full_like(self.event, HIT), self.event)
        self.event_step = torch.where(hit, self.k, self.event_step)
        self.hit_now = self.hit_now | hit
        f_ = fly(p_new, v_out, mask=hit, court=self.court, stream=self._stream)            # the return to its end (float64, one kernel)
        R = self.ret
        R["kind"] = torch.where(hit, f_["kind"], R["kind"])
        R["end"] = torch.where(hit[:, None], f_["end"].float(), R["end"])
        R["t"] = torch.where(hit, f_["t"].float(), R["t"])
        R["z_net"] = torch.where(hit, f_["z_net"].float(), R["z_net"])
        R["good"] = torch.where(hit, judge(f_["kind"], f_["end"], self.court, far=True), R["good"])

    def info(self) -> dict:
        out = super().info()
        out["shuttle"] = {"dt": C.SHUTTLE_DT, "k_drag": C.K_DRAG, "per_physics_step": self.per_sub,
                          "body_touch": self.body_touch, "court": self.court.describe(),
                          "contact": {"HEAD_W": CT.HEAD_W, "HEAD_H": CT.HEAD_H, "R_HEAD": CT.R_HEAD, "E_CENTRE": CT.E_CENTRE, "E_EDGE_LOSS": CT.E_EDGE_LOSS,
                                      "MU": CT.MU, "M_SHUTTLE": CT.M_SHUTTLE}}
        return out


__all__ = ["ShuttleTwin", "ShotSampler", "fly", "judge", "sh_step", "net_cross", "mirror", "advance", "NONE", "HIT", "NET", "LAND", "BODY",
           "EVENTS", "FACE", "SITE"]
