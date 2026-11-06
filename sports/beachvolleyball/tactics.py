"""Volleyball geometry for players (numpy only; the reference player carries a copy): the ball's flight with drag and
wind as /spec states it (one, or many at once), when it comes down through a height, the launch that carries it to a
point over a chosen apex, the palm (normal, velocity) that turns an incoming ball into an outgoing one by the impulse
law (a palm of a stroke's typical effective mass), a block's normal for a pass (a still palm of a block's effective
mass: the wrist's yaw on its stop), and the choice of a stroke from a table of contacts (strokes.py; /spec strokes):
the heading of a server, the stance of an attacker, the contacts a ball's path meets."""
from __future__ import annotations

import math

import numpy as np

from strokes import COLS

G = np.array([0.0, 0.0, -9.81])
M_EFF = 0.43                  # kg: a palm's effective mass in a stroke (/spec impact; measured 0.34-0.66, median 0.43)
BLOCK_MEFF = 6.0              # kg: a palm's in a block (the wrist's yaw on its stop; /spec impact: 5.1-11.9)
PUSH_MEFF = 1.1               # kg: a palm's in an active block (the arm bent, pushing; the BOSS's receives: 0.8-1.9,
                              # median 1.1)
PUSH_SPEED = 1.15             # an active block's palm speed along the normal at the contact per m/s of its swing (the
                              # BOSS's receives: 0.8-1.4, median 1.18)
RETURN_CLEAR = 0.4            # m: an active block's return clears the net by this much at best (its score)
BLOCK_ELEV = np.radians(np.arange(0.0, 90.1, 5.0))    # a block's normals tried: every 5 deg of elevation, azimuth
BLOCK_AZ = np.radians(np.arange(0.0, 360.0, 5.0))


class Flight:
    def __init__(self, ball_spec, wind=(0.0, 0.0)):
        self.r, self.m = ball_spec["diameter_m"] / 2, ball_spec["mass_kg"]
        self.k = 0.5 * ball_spec["air_density_kg_m3"] * ball_spec["cd"] * math.pi * self.r ** 2 / self.m
        self.e = ball_spec["restitution_hand"]
        self.wind = np.array([wind[0], wind[1], 0.0])

    def path(self, p, v, t_max=4.0, dt=0.01, floor=None):
        """[(t, p, v)] every dt until t_max or the ball's centre goes below `floor` (default: its radius)."""
        p, v = np.array(p, float), np.array(v, float)
        floor = self.r if floor is None else floor
        out, t = [(0.0, p.copy(), v.copy())], 0.0
        while t < t_max:                                   # constant acceleration over each step
            u = v - self.wind
            a = G - self.k * np.linalg.norm(u) * u
            p = p + v * dt + 0.5 * a * dt * dt
            v = v + a * dt
            t += dt
            out.append((t, p.copy(), v.copy()))
            if p[2] < floor:
                break
        return out

    def fly(self, p, V, t_max=4.0, dt=0.01):
        """Many flights at once (path's steps) from p (a point, or one per flight) at velocities V (N, 3): (landing
        (N, 3): where the centre comes down to the radius and when, nan if not by t_max; apex (N); the first crossing
        of the net's plane x = 0 (N, 2): the centre's height and y there, nan if none)."""
        V = np.array(V, float)
        P = np.broadcast_to(np.asarray(p, float), V.shape).copy()
        land, cross = np.full((len(V), 3), np.nan), np.full((len(V), 2), np.nan)
        top, t = P[:, 2].copy(), 0.0
        ix, crossed = np.arange(len(V)), np.zeros(len(V), bool)     # (the flights still up, packed: each row's
        while t < t_max and len(ix):                                 # arithmetic as the whole set's, bit for bit)
            u = V - self.wind
            a = G - self.k * np.linalg.norm(u, axis=1, keepdims=True) * u
            P1 = P + V * dt + 0.5 * a * dt * dt
            c = (np.sign(P[:, 0]) != np.sign(P1[:, 0])) & ~crossed
            if c.any():
                s = P[c, 0] / (P[c, 0] - P1[c, 0])
                cross[ix[c]] = (P[c] + s[:, None] * (P1[c] - P[c]))[:, 1:][:, ::-1]
                crossed |= c
            top[ix] = np.maximum(top[ix], P1[:, 2])
            down = P1[:, 2] < self.r
            V = V + a * dt
            if down.any():
                s = (P[down, 2] - self.r) / (P[down, 2] - P1[down, 2])
                land[ix[down]] = np.c_[(P[down] + s[:, None] * (P1[down] - P[down]))[:, :2], t + s * dt]
                up = ~down
                ix, crossed, P1, V = ix[up], crossed[up], P1[up], V[up]
            P = P1
            t += dt
        return land, top, cross

    def at_height(self, path, z):
        """(time, position, velocity) of path (path's list) where the ball's centre comes down through each height z
        (interpolated; nan where it does not)."""
        a = np.array([(t, *p, *v) for t, p, v in path if v[2] < 0][::-1]).reshape(-1, 7)    # (rising heights)
        f = [np.interp(z, a[:, 3], a[:, c], left=np.nan, right=np.nan) if len(a) > 1 else np.full(np.shape(z), np.nan)
             for c in range(7)]
        return f[0], np.stack(f[1:4], -1), np.stack(f[4:7], -1)

    def down_through(self, path, z):
        """(t, p, v) where the ball comes down through height z (interpolated), or None."""
        for (t0, p0, v0), (t1, p1, v1) in zip(path, path[1:]):
            if v1[2] < 0 and p0[2] >= z > p1[2]:
                s = (p0[2] - z) / (p0[2] - p1[2])
                return t0 + s * (t1 - t0), p0 + s * (p1 - p0), v0 + s * (v1 - v0)
        return None

    def launch(self, p0, target, apex):
        """The velocity that carries the ball from p0 to target (x, y, z) peaking `apex` m up (with drag): the
        drag-free answer, then a few corrections of the horizontal aim by where the ball actually comes down and of
        the climb by how high it actually goes."""
        p0, target = np.asarray(p0, float), np.asarray(target, float)
        apex = max(apex, p0[2] + 0.2, target[2] + 0.2)
        aim, rise = target.copy(), apex                  # the drag-free point and apex aimed at
        v = None
        for _ in range(6):
            vz = math.sqrt(2 * 9.81 * (rise - p0[2]))
            t = vz / 9.81 + math.sqrt(2 * max(0.0, rise - aim[2]) / 9.81)
            v = np.array([(aim[0] - p0[0]) / t, (aim[1] - p0[1]) / t, vz])
            path = self.path(p0, v, t_max=6.0, floor=target[2] - 1.0)
            got = self.down_through(path, target[2])
            if got is None:
                break
            miss, top = target[:2] - got[1][:2], max(q[1][2] for q in path)
            if np.linalg.norm(miss) < 0.05 and abs(apex - top) < 0.02:
                break
            aim[:2] += miss
            rise += apex - top
        return v

    def plate(self, v_in, v_out, m_eff=M_EFF):
        """(normal, speed along it) of a palm of effective mass m_eff that turns v_in into v_out: frictionless impulse,
        restitution e (the ball's normal speed changes by (1 + e) m_eff / (m_eff + m) of the palm's relative to it)."""
        v_in, v_out = np.asarray(v_in, float), np.asarray(v_out, float)
        d = v_out - v_in
        n = d / np.linalg.norm(d)
        return n, float(v_in @ n + np.linalg.norm(d) * (m_eff + self.m) / ((1 + self.e) * m_eff))


    def block_aim(self, B, v_in, h: int, target, court, rise=0.8, over=False, m_eff=None, normals=None,
                  v_s=None, swing=0.0):
        """A block's normal (a still palm of effective mass m_eff) for a ball whose centre meets it at B coming in at
        v_in, defending half h of the court (half length, half width, the net's top, the antennae's y): of the normals
        (BLOCK_ELEV x BLOCK_AZ) whose ball rises at least `rise` and comes down in our half (0.3 m inside its lines,
        0.5 m off the net, not crossing it), the most rise less 0.1 x the distance to target (x, y); else the most
        rise of those it sends over the net (inside the antennae, down in the other half 0.3 m inside its lines; an
        active block's at any rise, the clearest of the net up to RETURN_CLEAR, then nearest the half's middle); over:
        those over the net first; normals: these (unit, rows) in place of the grid; v_s: the palm's velocity (moving);
        swing: the palm's speed along each normal on top (m/s: an active block, plan.block_push; the palm then of
        effective mass PUSH_MEFF, at PUSH_SPEED x swing, as measured). (n, v_out, "pass" | "return") or None."""
        half_l, half_w, net_top, ant_y = court
        el, az = np.meshgrid(BLOCK_ELEV, BLOCK_AZ)
        N = np.c_[(np.cos(el) * np.cos(az)).ravel(), (np.cos(el) * np.sin(az)).ravel(), np.sin(el).ravel()] \
            if normals is None else np.atleast_2d(np.asarray(normals, float))
        v_in = np.asarray(v_in, float)
        m_eff = (PUSH_MEFF if swing else BLOCK_MEFF) if m_eff is None else m_eff
        un = N @ (v_in if v_s is None else v_in - np.asarray(v_s, float)) - PUSH_SPEED * swing
        N, un = N[un < 0], un[un < 0]
        V = v_in - ((1 + self.e) * m_eff / (m_eff + self.m) * un)[:, None] * N
        land, top, cross = self.fly(B, V, t_max=5.0)
        up = top - B[2] >= rise
        x, y = land[:, 0] * h, land[:, 1]
        inside = np.abs(y) <= half_w - 0.3
        own = up & np.isnan(cross[:, 0]) & (x >= 0.5) & (x <= half_l - 0.3) & inside
        ret = (up | bool(swing)) & (cross[:, 0] - self.r > net_top) & (np.abs(cross[:, 1]) + self.r < ant_y) & \
            (x <= -0.5) & (x >= 0.3 - half_l) & inside
        near = top - (0.1 if not swing else 1.0) * np.hypot(land[:, 0] - target[0], land[:, 1] - target[1])
                                                     # (an active block's passes all rise `rise`: the one nearest target)
        back = top if not swing else np.minimum(cross[:, 0] - self.r - net_top, RETURN_CLEAR) - \
            0.1 * np.hypot(land[:, 0] + h * half_l / 2, land[:, 1])     # (an active block's return: clear of the
                                                     # net by RETURN_CLEAR, then nearest the other half's middle)
        for kind, ok, score in (("return", ret, back), ("pass", own, near))[::1 if over else -1]:
            if ok.any():
                j = int(np.argmax(np.where(ok, score, -np.inf)))
                return N[j], V[j], kind
        return None


ARM = 0.36                    # m from the shoulder to the palm's centre at a hit (the arm a little bent)
SHOULDER = (0.14, 0.24)       # the shoulders' side offset and height above the trunk (torso_link; /spec arm_chain)


def stance(centre, n, facing, arm: str, overhead: bool, stand_trunk: float):
    """Where the robot stands (its x, y) and how far the palm's centre is then above where it can be, for a stroke along
    n: the arm is perpendicular to n (the palm moves along n by turning the shoulder, not by stretching the arm),
    pointing up for an overhead hit and forward for a bump; `facing` = the unit (x, y) the robot faces; the shoulder
    of the hitting arm (both: their middle) is ARM behind the palm's centre along the arm."""
    n = np.asarray(n, float)
    up = overhead and abs(n[2]) < 0.75                # a palm facing up (a set) is reached with the arms forward
    ref = np.array([0.0, 0.0, 1.0]) if up else np.array([facing[0], facing[1], 0.0])
    u = ref - (ref @ n) * n
    u /= np.linalg.norm(u)
    shoulder = np.asarray(centre, float) - ARM * u
    side = {"left": 1.0, "right": -1.0, "both": 0.0}[arm]
    left = np.array([-facing[1], facing[0]])
    xy = shoulder[:2] - side * SHOULDER[0] * left
    return xy, float(shoulder[2] - SHOULDER[1] - stand_trunk)


# ------------------------------------------------------------------------------------------------ strokes
def rotations(a):
    """Rotations about z by each angle of a: (n, 3, 3)."""
    c, s = np.cos(a), np.sin(a)
    out = np.zeros((len(a), 3, 3))
    out[:, 0, 0], out[:, 0, 1], out[:, 1, 0], out[:, 1, 1], out[:, 2, 2] = c, -s, s, c, 1.0
    return out


def ball_out(contacts, v_in, m: float, e: float):
    """The ball's velocity after each contact (rows of a table, the frame of their points) for a ball coming in at
    v_in (one, or one per row; the same frame): the impulse law with each contact's effective mass (restitution e, the
    ball's mass m)."""
    n, vs, me = contacts[:, COLS["n"]], contacts[:, COLS["vs"]], contacts[:, COLS["m_eff"]]
    v_in = np.broadcast_to(np.asarray(v_in, float), vs.shape)
    un = np.einsum("ij,ij->i", v_in - vs, n)
    dv = np.where(un < 0, -(1 + e) * me / (me + m) * un, 0.0)
    return v_in + dv[:, None] * n


def over(land, top, cross, h: int, court, r: float, margin):
    """Flights (Flight.fly) from half h of court (half length, half width, the net's top, the antennae's y, the
    service line's distance from the net) that cross the net inside the crossing space (margin[1] above it and inside
    the antennae) and come down in the other half (margin[0] inside its lines)."""
    half_l, half_w, net_top, ant_y, _ = court
    x = -h * land[:, 0]
    return (cross[:, 0] - r - margin[1] > net_top) & (np.abs(cross[:, 1]) + r + margin[1] < ant_y) & \
        (x > margin[0]) & (x < half_l - margin[0]) & (np.abs(land[:, 1]) < half_w - margin[0])


def legal_service(land, top, cross, h: int, court, r: float, margin, apex: float):
    """over, and a legal service: rising to apex at least, coming down margin[0] past court[4] from the net."""
    return over(land, top, cross, h, court, r, margin) & (top >= apex) & (-h * land[:, 0] > court[4] + margin[0])


def serve_aim(flight, tab, at, target, toss, box, face: float, turn: float, judge, yaw=None, ready=None):
    """A server's strokes: of the contacts (tab, the robot's frame) whose ball (its centre a radius along the normal
    from the face point) is inside box (forward, left, up ranges), the ball tossed onto it (toss: where it rests in
    the robot's frame, how far above that it leaves the palm, the toss's height: no drag), the robot standing at `at`
    (x, y) turned to aim each at target (within turn of `face`; or facing yaw), those whose ball judge (Flight.fly's
    arrays -> the good ones) passes and (ready: s after the toss leaves the palm each contact can be made at the
    earliest) comes down there in time, nearest target first: [(its row, the heading, the ball's centre at the contact
    in the robot's frame)]."""
    b = tab[:, COLS["pt"]] + tab[:, COLS["n"]] * flight.r
    keep = np.flatnonzero(((b >= np.array(box)[:, 0]) & (b <= np.array(box)[:, 1])).all(axis=1))
    rest, rise, height = toss
    b, v0 = b[keep], math.sqrt(2 * 9.81 * height)
    t = (v0 + np.sqrt(np.maximum(v0 * v0 - 2 * 9.81 * (b[:, 2] - rest[2] - rise), 0.0))) / 9.81   # the fall onto it
    early = np.zeros(len(b), bool) if ready is None else t < np.asarray(ready, float)[keep]
    V = np.c_[(b[:, :2] - np.asarray(rest, float)[:2]) / t[:, None], v0 - 9.81 * t]
    vo = ball_out(tab[keep], V, flight.m, flight.e)
    at = np.asarray(at, float)
    psi = np.full(len(b), math.atan2(target[1] - at[1], target[0] - at[0]) if yaw is None else yaw)
    for _ in range(3 if yaw is None else 0):             # aimed from where the ball is met
        C = at + np.einsum("nij,nj->ni", rotations(psi)[:, :2, :2], b[:, :2])
        psi = np.arctan2(target[1] - C[:, 1], target[0] - C[:, 0]) - np.arctan2(vo[:, 1], vo[:, 0])
    C = at + np.einsum("nij,nj->ni", rotations(psi)[:, :2, :2], b[:, :2])
    land, top, cross = flight.fly(np.c_[C, b[:, 2]], np.einsum("nij,nj->ni", rotations(psi), vo))
    good = np.flatnonzero(judge(land, top, cross) & ~early &
                          (np.abs((psi - face + math.pi) % (2 * math.pi) - math.pi) < turn))
    return [(int(keep[j]), float((psi[j] + math.pi) % (2 * math.pi) - math.pi), b[j])
            for j in good[np.argsort(np.hypot(*(land[good, :2] - target).T))]]


def recipe_aim(flight, recs, at, target, judge, face: float, turn: float, yaw=None, tol: float = 0.1):
    """Two-hand services (recipes: the ball's state just after the contact in the robot's frame, point and v_out) of a
    robot standing at `at` (x, y) turned to aim each at target (within turn of `face`; or facing yaw, within tol of the
    recipe's own aim): those whose ball judge (Flight.fly's arrays -> the good ones) passes, nearest target first:
    [(the recipe's index, the heading)]."""
    P, V = np.array([r["point"] for r in recs], float), np.array([r["v_out"] for r in recs], float)
    at = np.asarray(at, float)
    psi = np.full(len(recs), math.atan2(target[1] - at[1], target[0] - at[0]))
    for _ in range(3):                                   # aimed from where the ball is met
        C = at + np.einsum("nij,nj->ni", rotations(psi)[:, :2, :2], P[:, :2])
        psi = np.arctan2(target[1] - C[:, 1], target[0] - C[:, 0]) - np.arctan2(V[:, 1], V[:, 0])
    near = np.ones(len(recs), bool) if yaw is None else np.abs((psi - yaw + math.pi) % (2 * math.pi) - math.pi) < tol
    heading = psi if yaw is None else np.full(len(recs), yaw)
    C = at + np.einsum("nij,nj->ni", rotations(heading)[:, :2, :2], P[:, :2])
    land, top, cross = flight.fly(np.c_[C, P[:, 2]], np.einsum("nij,nj->ni", rotations(heading), V))
    good = np.flatnonzero(near & judge(land, top, cross) &
                          (np.abs((heading - face + math.pi) % (2 * math.pi) - math.pi) < turn))
    return [(int(j), float((heading[j] + math.pi) % (2 * math.pi) - math.pi))
            for j in good[np.argsort(np.hypot(*(land[good, :2] - target).T))]]


def toss_aim(flight, p, at, z: float, yaw: float, height: float, rise: float) -> tuple:
    """A toss's dx, dy (the robot's frame, heading yaw: where the ball comes back down to the height it rests at, drag
    and wind aside) of the ball resting at p that bring it down through height z at `at` (x, y) in flight's wind: a
    toss of `height` leaving the palm `rise` above p."""
    v0 = math.sqrt(2 * 9.81 * height)
    v, p0 = np.array([0.0, 0.0, v0]), np.asarray(p, float) + [0.0, 0.0, rise]
    for _ in range(3):
        got = flight.down_through(flight.path(p0, v), z)
        if got is None:
            break
        v[:2] += (np.asarray(at, float) - got[1][:2]) / got[0]
    t = (v0 + math.sqrt(v0 * v0 + 2 * 9.81 * rise)) / 9.81                     # back at its rest height (no drag)
    c, s = math.cos(yaw), math.sin(yaw)
    return round(float((c * v[0] + s * v[1]) * t), 4), round(float((-s * v[0] + c * v[1]) * t), 4)


def attack_aim(flight, tab, path, target, judge, can):
    """An attacker's stroke at a ball on path: each contact (tab) with the robot turned to aim it at target and
    standing where it meets the ball; of those it can make (can(rows, times, stances) -> bool array: the walk and the
    stroke in time, the stance allowed) whose ball judge passes, the one landing nearest target: (its row, where to
    stand (x, y), the heading) or None."""
    b = tab[:, COLS["pt"]] + tab[:, COLS["n"]] * flight.r
    t, B, V = flight.at_height(path, b[:, 2])
    want = np.arctan2(target[1] - B[:, 1], target[0] - B[:, 0])
    psi = want.copy()
    for _ in range(2):                                   # aimed: the outgoing ball's azimuth
        vo = ball_out(tab, np.einsum("nij,nj->ni", rotations(-psi), V), flight.m, flight.e)
        psi = want - np.arctan2(vo[:, 1], vo[:, 0])
    R = rotations(psi)
    vo = np.einsum("nij,nj->ni", R, ball_out(tab, np.einsum("nij,nj->ni", rotations(-psi), V), flight.m, flight.e))
    stand = B[:, :2] - np.einsum("nij,nj->ni", R, b)[:, :2]
    ok = np.isfinite(t)
    ok[ok] = can(np.flatnonzero(ok), t[ok], stand[ok])
    if not ok.any():
        return None
    land, top, cross = flight.fly(B[ok], vo[ok])
    good = judge(land, top, cross)
    if not good.any():
        return None
    j = np.flatnonzero(ok)[good][np.argmin(np.hypot(*(land[good, :2] - target).T))]
    return int(j), stand[j], float((psi[j] + math.pi) % (2 * math.pi) - math.pi)


def meeting(flight, tab, pose, path, gap: float):
    """The contacts (tab) of a robot standing at pose (x, y, heading) whose ball the ball's path meets: it comes down
    through the contact's ball-centre height within gap (across) of it. (their rows, the times, where the ball is
    then, its velocity after the contact (the world's frame))."""
    R = np.array([[math.cos(pose[2]), -math.sin(pose[2]), 0.0], [math.sin(pose[2]), math.cos(pose[2]), 0.0],
                  [0.0, 0.0, 1.0]])
    b = tab[:, COLS["pt"]] + tab[:, COLS["n"]] * flight.r
    t, B, V = flight.at_height(path, b[:, 2])
    near = np.hypot(*(B[:, :2] - pose[:2] - b[:, :2] @ R[:2, :2].T).T) < gap
    j = np.flatnonzero(near)
    return j, t[j], B[j], ball_out(tab[j], V[j] @ R, flight.m, flight.e) @ R.T
