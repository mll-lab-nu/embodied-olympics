"""The training environment: dronevec.Physics + the referee of race.Race (gates, contacts with the scene's boxes, the
safety line) + another drone (kinematic: the gate-centre spline at a seeded pace, sometimes stopping or crashing) +
Swift-style rewards. One env step = one decision of the peer protocol (3 control steps; the action decided now takes
effect 3 control steps later and holds 0.05 s).

Observation (OBS_DIM, every vector in the body frame unless said; the deployment copy is obs_np in policy_np.py):
  v_body/10 (3), gravity direction in body (3), omega_body/10 (3),
  next gate's 4 opening corners rel. (12)/10, the gate after's (12)/10,
  shutter of the next gate / the gate after: (on, lateral offset/1.5, lateral speed/3, offset in 0.5 s / 1.5,
  offset in 1 s / 1.5) x 2,
  panels x 2: (centre rel./10 (3), face direction (3), on),
  position rel. to the hall centre /20 (3, body yaw frame), z/8, battery_v/16,
  previous action (4), other drone: (rel. pos/10 (3), rel. vel/10 (3), on), passed/total, wind amplitude/3.
"""
from __future__ import annotations

import math

import numpy as np
import torch

import race as R
import dronevec as DV
from dronevec import Physics, quat_mat

OBS_DIM = 3 + 3 + 3 + 24 + 10 + 14 + 4 + 1 + 4 + 7 + 2
CORNERS = np.array([[0, 0.75, 0.75], [0, -0.75, 0.75], [0, -0.75, -0.75], [0, 0.75, -0.75]], float)
NBOX = 7


def gate_box_table(gc):
    """(G, 7, 6): each gate's boxes (local centre, half sizes); stands that do not exist get half size -1 (never hit)."""
    base = DV.gate_boxes()
    out = np.zeros((len(gc), NBOX, 6))
    for i, c in enumerate(gc):
        out[i, :5, :3], out[i, :5, 3:] = base[:, 0], base[:, 1]
        low = c[2] - R.OPENING / 2 - R.BORDER
        for k, y in enumerate((-R.OPENING / 2 - R.BORDER / 2, R.OPENING / 2 + R.BORDER / 2)):
            if low > 0.05:
                out[i, 5 + k] = [0, y, -R.OPENING / 2 - R.BORDER - low / 2, R.STAND, R.STAND, low / 2]
            else:
                out[i, 5 + k] = [0, 0, 0, -1, -1, -1]
    return out


def bank_extras(bank):
    B = len(bank["ng"])
    boxes = np.zeros((B, DV.NGMAX, NBOX, 6))
    boxes[..., 3:] = -1
    for b in range(B):
        n = bank["ng"][b]
        boxes[b, :n] = gate_box_table(bank["gc"][b, :n])
    bank["boxes"] = boxes
    sh_of = -np.ones((B, DV.NGMAX), np.int64)
    for b in range(B):
        for i in range(4):
            if bank["sh_v"][b, i]:
                sh_of[b, bank["sh_gate"][b, i]] = i
    bank["sh_of"] = sh_of
    return bank


def shutter_pos_fn(t, E):
    gy = E["shgy"]
    nrm = torch.stack([torch.cos(gy), torch.sin(gy), torch.zeros_like(gy)], -1)
    lat = torch.stack([-torch.sin(gy), torch.cos(gy), torch.zeros_like(gy)], -1)
    ph = 2 * math.pi * t[:, None] / E["per"] + E["pha"]
    return E["shgc"] + R.SHUTTER_OFFSET * nrm + (E["amp"][:, None] * torch.sin(ph))[..., None] * lat


def collide_fn(p, t, E):
    """True where the drone (a sphere of DRONE_R) touches a gate box, a panel or a shutter, or left the safety line."""
    r = DV.DRONE_R
    gc, gy = E["gc"], E["gy"]
    d = p[:, None, :] - gc
    c, s = torch.cos(gy), torch.sin(gy)
    loc = torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]], -1)   # (n,G,3)
    bx = E["boxes"]                                   # (n,G,7,6)
    q = (loc[:, :, None, :] - bx[..., :3]).abs() - bx[..., 3:]
    dist = torch.linalg.norm(q.clamp_min(0), dim=-1)
    valid = bx[..., 3] > 0
    hit = ((dist < r) & valid & E["gmask"][:, :, None]).flatten(1).any(-1)
    pc, py, pv = E["pc"], E["py"], E["pv"]
    d = p[:, None, :] - pc
    c, s = torch.cos(py), torch.sin(py)
    a1 = c * d[..., 0] + s * d[..., 1]                # along the panel's face
    a0 = -s * d[..., 0] + c * d[..., 1]               # across (thickness)
    q = torch.stack([a0.abs() - R.PANEL_THICKNESS / 2, a1.abs() - R.PANEL_WIDTH / 2,
                     d[..., 2].abs() - R.PANEL_HEIGHT / 2], -1)
    hit = hit | ((torch.linalg.norm(q.clamp_min(0), dim=-1) < r) & (pv > 0)).any(-1)
    sp = shutter_pos_fn(t, E)
    sy = E["shgy"]
    d = p[:, None, :] - sp
    c, s = torch.cos(sy), torch.sin(sy)
    loc0 = c * d[..., 0] + s * d[..., 1]
    loc1 = -s * d[..., 0] + c * d[..., 1]
    q = torch.stack([loc0.abs() - R.SHUTTER_THICKNESS / 2, loc1.abs() - E["sw"][:, None] / 2,
                     d[..., 2].abs() - (R.OPENING / 2 + R.BORDER)], -1)
    hit = hit | ((torch.linalg.norm(q.clamp_min(0), dim=-1) < r) & (E["shv"] > 0)).any(-1)
    bx_, by_, bz_ = R.BOUNDS["x"], R.BOUNDS["y"], R.BOUNDS["z"]
    oob = ~((p[:, 0] > bx_[0]) & (p[:, 0] < bx_[1]) & (p[:, 1] > by_[0]) & (p[:, 1] < by_[1])
            & (p[:, 2] > bz_[0]) & (p[:, 2] < bz_[1]))
    return hit | oob


def crossed_fn(before, after, passed, E):
    """race.Gate.crossed for each env's next gate."""
    k = passed % E["ng"]
    gc = torch.gather(E["gc"], 1, k[:, None, None].expand(-1, 1, 3))[:, 0]
    gy = torch.gather(E["gy"], 1, k[:, None])[:, 0]
    c, s = torch.cos(gy), torch.sin(gy)

    def loc(p):
        d = p - gc
        return torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], -1)
    a, bb = loc(before), loc(after)
    fwd = (a[:, 0] < 0) & (bb[:, 0] >= 0)
    den = torch.where(fwd, bb[:, 0] - a[:, 0], torch.ones_like(a[:, 0]))
    fr = -a[:, 0] / den
    pt = a + fr[:, None] * (bb - a)
    inside = (pt[:, 1].abs() <= R.OPENING / 2 - R.RADIUS) & (pt[:, 2].abs() <= R.OPENING / 2 - R.RADIUS)
    return fwd & inside


def ctrl_fn(st, thr, rates, passed, alive, crash, finished, total, E, c):
    """One control step's 5 physics substeps with the referee after each (race.Race.step)."""
    for _ in range(DV.SUB):
        before = st["pos"]
        st = DV.phys_substep(st, thr, rates, c)
        hit = collide_fn(st["pos"], st["t"], E) & alive
        crash = crash | hit
        alive = alive & ~hit
        cr = crossed_fn(before, st["pos"], passed, E) & alive
        passed = passed + cr.long()
        fin = cr & (passed >= total)
        finished = finished | fin
        alive = alive & ~fin
    return st, passed, alive, crash, finished


class Env:
    def __init__(self, bank, n, dev="cpu", dt=torch.float32, cfg=None, seed=0):
        self.n, self.dev, self.dt = n, dev, dt
        self.cfg = dict(p_startline=0.35, p_other=0.6, other_v=(1.0, 17.0), other_stop=0.15, other_crash=0.25,
                        max_steps=1500, w_prog=1.0, w_crash=5.0, w_rate=2e-4, w_dact=1e-4, other_r=0.5,
                        level_p=(0.15, 0.25, 0.6), soc=(0.55, 0.95), gate_bonus=0.0,
                        other_ds=(-15.0, 15.0), w_prox=0.0, prox_r=1.5,
                        delay_p=(0.0, 0.0, 0.0, 1.0),   # PPTRAIN: P(effect delay d = 0, 1, 2, 3 control steps)
                        other_stop_s=(0.5, 4.5),        # PPTRAIN: the other drone's standing time (s) when it stops
                        pair_frac=0.0, pair_r=0.45)     # PPTRAIN self-play: the share of envs flown in pairs (the other
                                                        # drone = the partner env's drone, the same policy), contact radius
        self.cfg.update(cfg or {})
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        T = lambda x, d=dt: torch.as_tensor(x, dtype=d, device=dev)   # noqa: E731
        bank = bank_extras(dict(bank))
        self.B = len(bank["ng"])
        self.b_gc, self.b_gy = T(bank["gc"]), T(bank["gy"])
        self.b_ng, self.b_lv = T(bank["ng"], torch.long), T(bank["lv"], torch.long)
        self.b_pc, self.b_py, self.b_pv = T(bank["pc"]), T(bank["py"]), T(bank["pv"])
        self.b_shg, self.b_shv, self.b_shof = T(bank["sh_gate"], torch.long), T(bank["sh_v"]), T(bank["sh_of"], torch.long)
        self.b_back = T(bank["back"])
        self.b_path, self.b_ds = T(bank["path"]), T(bank["path_ds"])
        self.b_boxes = T(bank["boxes"])
        self.lv_idx = [torch.nonzero(self.b_lv == L).flatten() for L in (1, 2, 3)]
        self.ph = Physics(n, dev, dt)
        G = DV.NGMAX
        zz = lambda *sh, d=dt: torch.zeros(n, *sh, dtype=d, device=dev)   # noqa: E731
        self.E = dict(gc=zz(G, 3), gy=zz(G), boxes=zz(G, NBOX, 6), ng=zz(d=torch.long) + 1,
                      gmask=zz(G, d=torch.bool), pc=zz(2, 3), py=zz(2), pv=zz(2), shgc=zz(4, 3), shgy=zz(4),
                      amp=zz(), sw=zz(), shv=zz(4), per=zz(4) + 5, pha=zz(4))
        self.t_amp = torch.tensor([R.SHUTTERS[i]["amplitude"] for i in (1, 2, 3)], dtype=dt, device=dev)
        self.t_sw = torch.tensor([R.SHUTTERS[i]["width"] for i in (1, 2, 3)], dtype=dt, device=dev)
        self.ctrl = torch.compile(ctrl_fn, dynamic=False) if self.cfg.get("compile") else ctrl_fn
        z = lambda *s, d=dt: torch.zeros(n, *s, dtype=d, device=dev)   # noqa: E731
        self.bi = z(d=torch.long)
        self.passed = z(d=torch.long)
        self.steps = z(d=torch.long)
        self.cmd_thr, self.cmd_rates, self.cmd_left = z(), z(3), z(d=torch.long)
        self.pend, self.prev_a = z(4), z(4)
        self.has_pend = z(d=torch.bool)
        self.delay = z(d=torch.long) + 3
        self.sh_per, self.sh_pha = z(4), z(4)
        self.o_on, self.o_s, self.o_v, self.o_t0, self.o_slot = z(d=torch.bool), z(), z(), z(), z(d=torch.long)
        self.o_off = z(3)
        self.o_stop0, self.o_stop1, self.o_crash = z(), z(), z()
        self.o_pos, self.o_vel = z(3), z(3)
        self.o_end = z(d=torch.bool)
        self.ret, self.len_ = z(), z(d=torch.long)
        self.sl = z(d=torch.bool)
        self.spd_hist = z(17)
        m = int(n * float(self.cfg["pair_frac"]) / 2)  # PPTRAIN self-play: envs i < m and i + m fly one heat together
        self.npair = m
        self.partner = torch.full((n,), -1, dtype=torch.long, device=dev)
        if m:
            ar = torch.arange(m, device=dev)
            self.partner[ar], self.partner[ar + m] = ar + m, ar
        self.is_pair = self.partner >= 0
        self.reset(torch.arange(n, device=dev))

    # ------------------------------------------------------------------------------------------------ helpers
    def rand(self, *s):
        return torch.rand(*s, generator=self.gen, device=self.dev, dtype=self.dt)

    def other_at(self, idx, t):
        """The other drone's path position / velocity at time t for envs idx."""
        b, slot = self.bi[idx], self.o_slot[idx]
        tt = t - self.o_t0[idx]
        v = self.o_v[idx]
        # distance flown: ramp at 8 m/s^2 up to v; standing still between stop0 and stop1
        ramp = v / 8.0
        def dist(x):
            x = x.clamp_min(0)
            return torch.where(x < ramp, 4.0 * x * x, 4.0 * ramp * ramp + v * (x - ramp))
        moving = tt - (tt.clamp(self.o_stop0[idx], self.o_stop1[idx]) - self.o_stop0[idx])
        s = dist(moving)
        ds = self.b_ds[b, slot]
        P = self.b_path.shape[2]
        self.o_end_part = s / ds > P - 1.001
        u = (s / ds).clamp(0, P - 1.001)
        i0 = u.floor().long()
        f = (u - i0)[:, None]
        path = self.b_path[b, slot]
        p0 = path[torch.arange(len(idx), device=self.dev), i0]
        p1 = path[torch.arange(len(idx), device=self.dev), i0 + 1]
        tan = (p1 - p0) / torch.linalg.norm(p1 - p0, dim=-1, keepdim=True).clamp_min(1e-6)
        stopped = (tt > self.o_stop0[idx]) & (tt < self.o_stop1[idx])
        spd = torch.where(moving < ramp, 8.0 * moving.clamp_min(0), v)
        spd = torch.where(stopped | (tt < 0), torch.zeros_like(spd), spd)
        side = torch.stack([-tan[:, 1], tan[:, 0], torch.zeros_like(tan[:, 0])], -1)
        side = side / torch.linalg.norm(side, dim=-1, keepdim=True).clamp_min(1e-6)
        off = self.o_off[idx]
        pos = p0 + f * (p1 - p0) + off[:, 0:1] * side + off[:, 2:3] * torch.tensor([0, 0, 1.0], dtype=self.dt,
                                                                                  device=self.dev)
        if len(idx) == self.n:
            self.o_end = self.o_end_part
        else:
            self.o_end[idx] = self.o_end_part
        return pos, tan * spd[:, None]

    # ------------------------------------------------------------------------------------------------ reset
    def reset(self, idx):
        if len(idx) == 0:
            return
        k = len(idx)
        c = self.cfg
        lp = torch.tensor(c["level_p"], device=self.dev)
        L = torch.multinomial(lp, k, replacement=True, generator=self.gen)
        b = torch.empty(k, dtype=torch.long, device=self.dev)
        for li in range(3):
            m = L == li
            if m.any():
                pool = self.lv_idx[li]
                b[m] = pool[torch.randint(len(pool), (int(m.sum()),), generator=self.gen, device=self.dev)]
        self.bi[idx] = b
        pb = idx[(idx >= self.npair) & (idx < 2 * self.npair)] if self.npair else idx[:0]   # pair members B in idx
        if len(pb):                                   # (pairs always reset together: step() ends both)
            self.bi[pb] = self.bi[self.partner[pb]]
            b = self.bi[idx]
        n = self.b_ng[b]
        lvl = self.b_lv[b]
        ph = self.ph
        winds = torch.tensor([R.LEVELS[i]["wind"] for i in (1, 2, 3)], dtype=self.dt, device=self.dev)
        gusts = torch.tensor([R.LEVELS[i]["gust"] for i in (1, 2, 3)], dtype=self.dt, device=self.dev)
        ph.wind_amp[idx] = winds[lvl - 1]
        ph.gust_sigma[idx] = gusts[lvl - 1]
        ph.wind_phase[idx] = self.rand(k, 3) * 2 * math.pi
        per_lo = torch.tensor([R.SHUTTERS[i]["periods"][0] for i in (1, 2, 3)], dtype=self.dt, device=self.dev)
        per_hi = torch.tensor([R.SHUTTERS[i]["periods"][1] for i in (1, 2, 3)], dtype=self.dt, device=self.dev)
        self.sh_per[idx] = per_lo[lvl - 1, None] + self.rand(k, 4) * (per_hi - per_lo)[lvl - 1, None]
        self.sh_pha[idx] = self.rand(k, 4) * 2 * math.pi
        if len(pb):                                   # one heat: the same shutter timing and wind
            pa = self.partner[pb]
            self.sh_per[pb], self.sh_pha[pb] = self.sh_per[pa], self.sh_pha[pa]
            ph.wind_phase[pb] = ph.wind_phase[pa]
        self.refresh_cache(idx)
        inpair = self.is_pair[idx]
        startline = (self.rand(k) < c["p_startline"]) | inpair
        slot = (self.rand(k) < 0.5).long()
        if len(pb):                                   # side by side: B takes the other slot
            full = torch.zeros(self.n, dtype=torch.long, device=self.dev)
            full[idx] = slot
            full[pb] = 1 - full[self.partner[pb]]
            slot = full[idx]
        # --- start line: hovering in its slot, facing +x (gate 1's yaw is 0)
        g1 = self.b_gc[b, 0]
        lat = torch.tensor(R.slot_offsets(2), dtype=self.dt, device=self.dev)[slot]
        p_sl = g1 - self.b_back[b, None] * torch.tensor([1.0, 0, 0], dtype=self.dt, device=self.dev)
        p_sl = p_sl + lat[:, None] * torch.tensor([0, 1.0, 0], dtype=self.dt, device=self.dev)
        # --- mid-course: on the way to gate j of lap l
        j = (self.rand(k) * n).long().clamp(max=n - 1)
        lap = (self.rand(k) * 3).long().clamp(max=2)
        j = torch.where((j == 0) & (lap == 0), torch.ones_like(j), j)
        prev = self.b_gc[b, (j - 1) % n]
        cur = self.b_gc[b, j]
        f = 0.15 + 0.7 * self.rand(k)
        p_mc = prev + f[:, None] * (cur - prev) + (self.rand(k, 3) - 0.5) * torch.tensor([1.0, 1.0, 0.8], dtype=self.dt,
                                                                                         device=self.dev)
        d = cur - p_mc
        dn = d / torch.linalg.norm(d, dim=-1, keepdim=True)
        spd = self.rand(k) * 14.0
        yaw = torch.atan2(d[:, 1], d[:, 0]) + (self.rand(k) - 0.5) * 0.6
        roll, pitch = (self.rand(k) - 0.5) * 0.6, (self.rand(k) - 0.5) * 0.6 + 0.3 * spd / 14
        cy, sy, cp, sp, cr, sr = (torch.cos(yaw / 2), torch.sin(yaw / 2), torch.cos(pitch / 2), torch.sin(pitch / 2),
                                  torch.cos(roll / 2), torch.sin(roll / 2))
        q_mc = torch.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                            cr * cp * sy - sr * sp * cy], -1)
        ident = torch.tensor([1.0, 0, 0, 0], dtype=self.dt, device=self.dev).expand(k, 4)
        ph.pos[idx] = torch.where(startline[:, None], p_sl, p_mc)
        ph.vel[idx] = torch.where(startline[:, None], torch.zeros_like(p_sl), dn * spd[:, None])
        ph.quat[idx] = torch.where(startline[:, None], ident, q_mc)
        ph.w[idx] = torch.where(startline[:, None], torch.zeros_like(p_sl), (self.rand(k, 3) - 0.5) * 2.0)
        soc = torch.where(startline, torch.full_like(f, R.VEHICLE["battery"]["soc_start"]),
                          c["soc"][0] + self.rand(k) * (c["soc"][1] - c["soc"][0]))
        ph.init_hover(idx, soc)
        ph.t[idx] = torch.where(startline, torch.zeros_like(f), self.rand(k) * 120.0)
        self.sl[idx] = startline
        self.passed[idx] = torch.where(startline, torch.zeros_like(j), lap * n + j)
        self.steps[idx] = 0
        self.cmd_thr[idx] = ph.duty[idx, 0]
        self.cmd_rates[idx] = 0
        self.cmd_left[idx] = 0
        hov = torch.stack([2 * ph.duty[idx, 0] - 1, *[torch.zeros_like(f)] * 3], -1)
        self.pend[idx] = hov
        self.prev_a[idx] = hov
        self.has_pend[idx] = False
        dp = torch.tensor(c["delay_p"], device=self.dev, dtype=torch.float32)
        self.delay[idx] = torch.multinomial(dp, k, replacement=True, generator=self.gen)
        # --- the other drone
        on = self.rand(k) < c["p_other"]
        self.o_on[idx] = on
        self.o_slot[idx] = torch.where(startline, 1 - slot, (self.rand(k) < 0.5).long())
        self.o_v[idx] = c["other_v"][0] + self.rand(k) * (c["other_v"][1] - c["other_v"][0])
        self.o_off[idx] = (self.rand(k, 3) - 0.5) * torch.tensor([0.8, 0, 0.6], dtype=self.dt, device=self.dev)
        # start time: start line: 0-1.5 s late; mid-course: placed near the ego's progress (path arc of gate j)
        ds = self.b_ds[b, self.o_slot[idx]]
        path = self.b_path[b, self.o_slot[idx]]
        dd = torch.linalg.norm(path - ph.pos[idx][:, None, :], dim=-1)
        s_ego = dd.argmin(-1).to(self.dt) * ds
        lo_, hi_ = c["other_ds"]
        s_other = (s_ego + lo_ + self.rand(k) * (hi_ - lo_)).clamp_min(0)
        v = self.o_v[idx]
        # distance at time tt (no stop): ramp then constant: invert for a start time t0 such that it is at s_other now
        ramp = v / 8.0
        sr = 4.0 * ramp * ramp
        tt_need = torch.where(s_other < sr, torch.sqrt(s_other / 4.0), ramp + (s_other - sr) / v)
        t0_mc = ph.t[idx] - tt_need
        self.o_t0[idx] = torch.where(startline, self.rand(k) * 1.5, t0_mc)
        stop = self.rand(k) < c["other_stop"]
        st0 = (ph.t[idx] - self.o_t0[idx]) + self.rand(k) * 15.0
        self.o_stop0[idx] = torch.where(stop, st0, torch.full_like(st0, 1e9))
        lo_s, hi_s = c["other_stop_s"]                   # PPTRAIN: how long it stands (a blocker hovers long)
        self.o_stop1[idx] = torch.where(stop, st0 + lo_s + self.rand(k) * (hi_s - lo_s), torch.full_like(st0, 1e9))
        crash = self.rand(k) < c["other_crash"]
        self.o_crash[idx] = torch.where(crash, ph.t[idx] + 1.0 + self.rand(k) * 20.0, torch.full_like(st0, 1e9))
        self.o_pos[idx], self.o_vel[idx] = self.other_at(idx, ph.t[idx])
        pm = idx[inpair]
        if len(pm):                                   # the partner's drone, never stopping, crashing or ending its path
            self.o_on[pm] = True
            self.o_crash[pm] = 1e9
            self.o_stop0[pm] = 1e9
            self.o_stop1[pm] = 1e9
            self.o_end[pm] = False
            self.o_pos[pm], self.o_vel[pm] = ph.pos[self.partner[pm]], ph.vel[self.partner[pm]]
        self.ret[idx] = 0
        self.len_[idx] = 0
        self.spd_hist[idx] = torch.linalg.norm(ph.vel[idx], dim=-1)[:, None].expand(-1, 17)

    # ------------------------------------------------------------------------------------------------ referee
    def refresh_cache(self, idx):
        """Per-env copies of the course data the referee reads every substep (set at reset)."""
        b = self.bi[idx]
        E = self.E
        E["gc"][idx], E["gy"][idx], E["boxes"][idx] = self.b_gc[b], self.b_gy[b], self.b_boxes[b]
        E["ng"][idx] = self.b_ng[b]
        E["gmask"][idx] = torch.arange(DV.NGMAX, device=self.dev)[None] < self.b_ng[b][:, None]
        E["pc"][idx], E["py"][idx], E["pv"][idx] = self.b_pc[b], self.b_py[b], self.b_pv[b]
        shg = self.b_shg[b]
        E["shgc"][idx] = torch.gather(self.b_gc[b], 1, shg[..., None].expand(-1, -1, 3))
        E["shgy"][idx] = torch.gather(self.b_gy[b], 1, shg)
        lv = self.b_lv[b] - 1
        E["amp"][idx] = self.t_amp[lv]
        E["sw"][idx] = self.t_sw[lv]
        E["shv"][idx] = self.b_shv[b]
        E["per"][idx], E["pha"][idx] = self.sh_per[idx], self.sh_pha[idx]

    def collide(self):
        return collide_fn(self.ph.pos, self.ph.t, self.E)

    def shutter_pos(self, t):
        return shutter_pos_fn(t, self.E)

    def crossed(self, before, after):
        return crossed_fn(before, after, self.passed, self.E)

    # ------------------------------------------------------------------------------------------------ step
    def target_dist(self, passed):
        b = self.bi
        n = self.b_ng[b]
        return torch.linalg.norm(self.ph.pos - self.b_gc[b, passed % n], dim=-1)

    def step(self, action):
        """action (n,4) in [-1,1] (clipped here). Returns obs, reward, done, info."""
        c = self.cfg
        a = action.clamp(-1, 1)
        ph = self.ph
        # PPTRAIN: the decision's effect delay d (control steps, per env: cfg delay_p over 0..3). d = 3: the decision
        # made one env step ago (3 control steps) takes effect now (the official L3's training protocol); d < 3: this
        # decision takes effect after d control steps of this env step (the practice player: every 3 steps, L = 0, d = 0)
        late = self.delay == 3
        thr_old = (self.pend[:, 0] + 1) / 2
        rates_old = self.pend[:, 1:] * ph.c.RATE_MAX
        full = torch.full_like(self.cmd_left, round(DV.CMD_DURATION / DV.DT))
        go = self.has_pend & late
        self.cmd_thr = torch.where(go, thr_old, self.cmd_thr)
        self.cmd_rates = torch.where(go[:, None], rates_old, self.cmd_rates)
        self.cmd_left = torch.where(go, full, self.cmd_left)
        prev_applied = self.pend.clone()
        self.prev_a = torch.where(self.has_pend[:, None], self.pend, self.prev_a)
        self.pend = a
        self.has_pend[:] = True
        thr_new = (a[:, 0] + 1) / 2
        rates_new = a[:, 1:] * ph.c.RATE_MAX
        total = 3 * self.b_ng[self.bi] + 1
        old_passed = self.passed.clone()
        d_before = self.target_dist(self.passed)
        alive = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        crash = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        finished = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        hit_other = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        ended_ok = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        for i_sub in range(DV.D_STEPS):
            now = self.delay == i_sub
            self.cmd_thr = torch.where(now, thr_new, self.cmd_thr)
            self.cmd_rates = torch.where(now[:, None], rates_new, self.cmd_rates)
            self.cmd_left = torch.where(now, full, self.cmd_left)
            ph.update_gust()
            if self.npair:                            # one wind field per heat
                ph.gust[self.npair:2 * self.npair] = ph.gust[:self.npair]
            rates = torch.where((self.cmd_left > 0)[:, None], self.cmd_rates, torch.zeros_like(self.cmd_rates))
            st, self.passed, alive, crash, finished = self.ctrl(ph.state(), self.cmd_thr, rates, self.passed, alive,
                                                                crash, finished, total, self.E, ph.c)
            ph.set_state(st)
            self.cmd_left = (self.cmd_left - 1).clamp_min(0)
            # the other drone (control-step resolution)
            self.o_pos, self.o_vel = self.other_at(torch.arange(self.n, device=self.dev), ph.t)
            on = self.o_on & (ph.t < self.o_crash) & ~self.o_end
            if self.npair:                            # self-play: the partner's drone while it flies
                P = 2 * self.npair
                self.o_pos[:P], self.o_vel[:P] = ph.pos[self.partner[:P]], ph.vel[self.partner[:P]]
                self.o_end[:P] = False
                on = torch.where(self.is_pair, alive[self.partner.clamp_min(0)], on)
            dvec = self.o_pos - ph.pos
            dist = torch.linalg.norm(dvec, dim=-1)
            near = on & (dist < torch.where(self.is_pair, torch.full_like(dist, c["pair_r"]), torch.full_like(dist, c["other_r"]))) & alive
            # the referee's fault call (race.Race.blame, closing speeds): the drone closing faster by 0.5 m/s is at
            # fault; a collision the other drone caused ends the flight without the crash penalty
            u = dvec / dist.clamp_min(1e-6)[:, None]
            ta, tb = (ph.vel * u).sum(-1), -(self.o_vel * u).sum(-1)
            mine = near & ~(tb - ta >= 0.5) if c.get("fault_aware") else near
            if c.get("fault_aware"):                     # the brake test (race.Race._brake_test): ahead of the other
                g_k = self.passed % self.E["ng"]         # drone, braked > 8 m/s^2 over 0.5 s, no gate within 3 m ahead
                gc_ = torch.gather(self.E["gc"], 1, g_k[:, None, None].expand(-1, 1, 3))[:, 0]
                gy_ = torch.gather(self.E["gy"], 1, g_k[:, None])[:, 0]
                ahead_x = -(torch.cos(gy_) * (ph.pos[:, 0] - gc_[:, 0]) + torch.sin(gy_) * (ph.pos[:, 1] - gc_[:, 1]))
                decel = (self.spd_hist[:, 0] - torch.linalg.norm(ph.vel, dim=-1)) / 0.5
                behind = (dvec * ph.vel).sum(-1) < 0
                brake = near & behind & (decel > 8.0) & ~((ahead_x >= -0.5) & (ahead_x <= 3.0))
                mine = mine | brake
            hit_other |= near
            crash |= mine
            ended_ok |= near & ~mine
            alive &= ~near
        self.o_on = self.o_on & (ph.t < self.o_crash) & ~self.o_end
        self.spd_hist = torch.cat([self.spd_hist[:, 1:], torch.linalg.norm(ph.vel, dim=-1)[:, None]], 1)
        # progress reward (Swift): the distance to the target gate's centre that the step removed
        n = self.b_ng[self.bi]
        passed_now = self.passed > old_passed
        d_old_now = self.target_dist(old_passed)
        gap = torch.linalg.norm(self.b_gc[self.bi, self.passed % n] - self.b_gc[self.bi, old_passed % n], dim=-1)
        prog = torch.where(passed_now & ~finished, d_before + gap - self.target_dist(self.passed),
                           torch.where(finished, d_before, d_before - d_old_now))
        r = c["w_prog"] * prog
        r = r + c["gate_bonus"] * (self.passed - old_passed).to(self.dt)
        r = r - c["w_rate"] * torch.linalg.norm(a[:, 1:] * ph.c.RATE_MAX, dim=-1)
        r = r - c["w_dact"] * ((a - prev_applied) ** 2).sum(-1)
        if c["w_prox"]:                                  # keep a margin to the other drone (the fault rules)
            don = self.o_on & (ph.t < self.o_crash) & ~self.o_end
            dd = torch.linalg.norm(self.o_pos - ph.pos, dim=-1)
            uu = (self.o_pos - ph.pos) / dd.clamp_min(1e-6)[:, None]
            closing = ((ph.vel - self.o_vel) * uu).sum(-1).clamp_min(0)       # m/s towards the other drone
            r = r - c["w_prox"] * don.to(self.dt) * ((c["prox_r"] - dd) / c["prox_r"]).clamp_min(0) * closing / 5
        r = torch.where(crash, r - c["w_crash"], r)
        self.steps += 1
        trunc = (self.steps >= c["max_steps"]) & ~crash & ~finished & ~ended_ok
        done = crash | finished | trunc | ended_ok
        if self.npair:                                # a pair's heat ends for both: the one still flying is truncated
            pd = done & self.is_pair                  # (its value bootstraps the rest of its flight)
            other_done = torch.zeros_like(done)
            other_done[self.is_pair] = pd[self.partner[self.is_pair]]
            cut = other_done & ~done
            trunc = trunc | cut
            done = done | cut
        self.ret += r
        self.len_ += 1
        info = dict(crash=crash, finished=finished, trunc=trunc, hit_other=hit_other,
                    passed=self.passed.clone(), ret=self.ret.clone(), length=self.len_.clone(), t=ph.t.clone(),
                    level=self.b_lv[self.bi].clone(), startline=self.sl.clone(),
                    other=self.o_on.clone())
        # value bootstrap on truncation: the caller needs obs before reset
        obs_final = self.observe() if bool(trunc.any()) else None
        idx = torch.nonzero(done).flatten()
        self.reset(idx)
        return self.observe(), r, done, trunc, obs_final, info

    # ------------------------------------------------------------------------------------------------ observe
    def observe(self):
        ph = self.ph
        b = self.bi
        n = self.b_ng[b]
        Rm = quat_mat(ph.quat)                           # body -> world
        RT = Rm.transpose(1, 2)
        tob = lambda v: torch.einsum("nij,nj->ni", RT, v)   # noqa: E731
        k0 = self.passed % n
        k1 = (self.passed + 1) % n
        feats = [tob(ph.vel) / 10, tob(torch.tensor([0, 0, -1.0], dtype=self.dt, device=self.dev).expand_as(ph.vel)),
                 ph.w / 10]
        corners = torch.as_tensor(CORNERS, dtype=self.dt, device=self.dev)
        for k in (k0, k1):
            gc, gy = self.b_gc[b, k], self.b_gy[b, k]
            c, s = torch.cos(gy), torch.sin(gy)
            wx = c[:, None] * corners[None, :, 0] - s[:, None] * corners[None, :, 1]
            wy = s[:, None] * corners[None, :, 0] + c[:, None] * corners[None, :, 1]
            wz = corners[None, :, 2].expand_as(wx)
            cw = gc[:, None, :] + torch.stack([wx, wy, wz], -1) - ph.pos[:, None, :]
            feats.append(torch.einsum("nij,nkj->nki", RT, cw).flatten(1) / 10)
        t = ph.t
        for k in (k0, k1):
            si = self.b_shof[b, k]
            on = (si >= 0).to(self.dt)
            sic = si.clamp_min(0)
            amp = torch.tensor([R.SHUTTERS[i]["amplitude"] for i in (1, 2, 3)], dtype=self.dt,
                               device=self.dev)[self.b_lv[b] - 1]
            per = torch.gather(self.sh_per, 1, sic[:, None])[:, 0]
            pha = torch.gather(self.sh_pha, 1, sic[:, None])[:, 0]
            arg = 2 * math.pi * t / per + pha
            om = 2 * math.pi / per
            feats.append(torch.stack([on, on * amp * torch.sin(arg) / 1.5, on * amp * om * torch.cos(arg) / 3,
                                      on * amp * torch.sin(arg + om * 0.5) / 1.5,
                                      on * amp * torch.sin(arg + om * 1.0) / 1.5], -1))
        for i in range(2):
            pv = self.b_pv[b, i]
            rel = tob(self.b_pc[b, i] - ph.pos) * pv[:, None] / 10
            py = self.b_py[b, i]
            dr = tob(torch.stack([torch.cos(py), torch.sin(py), torch.zeros_like(py)], -1)) * pv[:, None]
            feats += [rel, dr, pv[:, None]]
        centre = torch.tensor([R.CENTRE[0], R.CENTRE[1], 0.0], dtype=self.dt, device=self.dev)
        yaw = torch.atan2(Rm[:, 1, 0], Rm[:, 0, 0])
        dc = ph.pos - centre
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        feats.append(torch.stack([cy * dc[:, 0] + sy * dc[:, 1], -sy * dc[:, 0] + cy * dc[:, 1],
                                  torch.zeros_like(cy)], -1) / 20)
        feats.append(ph.pos[:, 2:3] / 8)
        feats.append(ph.v_term[:, None] / 16)
        feats.append(self.pend)                          # the decision in flight (takes effect at the next step)
        on = self.o_on.to(self.dt)[:, None]
        feats += [tob(self.o_pos - ph.pos) * on / 10, tob(self.o_vel - ph.vel) * on / 10, on]
        total = (3 * n + 1).to(self.dt)
        feats.append((self.passed.to(self.dt) / total)[:, None])
        feats.append(ph.wind_amp[:, None] / 3)
        return torch.cat(feats, -1)
