"""SSL-Vision for the twin, batched: what a seat sees of the ball and the other robots (sim/vision.py's model).

Per env, from the true states after each control step:
  * a frame is captured at the first control step at or after each 15 ms tick (frame_dt; 66.7 Hz on average) and
    delivered vision_delay_steps (4) control steps later (40 ms), as the official world does;
  * detections carry ER-Force RC2021 noise (position stddev, orientation stddev), the ball is missed with probability
    missing_ball_detections, a ball in the air is reported where the ray from the nearest camera through it meets
    the carpet (SSL-Vision assumes balls on the ground);
  * the official world's tracker (sim/vision.py _Tracker: alpha-beta, gate 0.5 m, a ball lost after 0.5 s unseen)
    filters the delivered detections: position and velocity of the ball and of every robot.
Not modelled (documented gaps): the occlusion of the ball by robots (enable_invisible_ball), false balls at the
dribbler, camera overlap (one detection per object instead of up to four averaged), detection areas and pixels.
Own robots are tracked too (every robot index): since soccer_ssl-12 a seat gets its own robots only through SSL-Vision
(S14; the match's observation has no own pose); the twin's state() stays the true state, a training tool's view.
"""
from __future__ import annotations

import torch


class BatchedVision:
    def __init__(self, world, history: int):
        w = self.w = world
        p = self.p = world.p
        B, R, dev, dt = w.B, w.R, w.device, w.dtype
        self.H = int(history) + p.vision_delay_steps + 1
        self.ring_ball = torch.zeros(self.H, B, 3, device=dev, dtype=dt)
        self.ring_rob = torch.zeros(self.H, B, R, 3, device=dev, dtype=dt)
        self.ring_k = torch.full((self.H, B), -1, device=dev, dtype=torch.long)
        self.ring_ep = torch.full((self.H, B), -1, device=dev, dtype=torch.long)
        self.g = 0                                            # the global step counter (all envs step together)
        self.ep = torch.zeros(B, device=dev, dtype=torch.long)
        self.cam = torch.tensor(p.cam_xy, device=dev, dtype=dt)               # (4, 2)
        # the tracker
        self.ball = torch.zeros(B, 4, device=dev, dtype=dt)                   # x, y, vx, vy
        self.ball_t = torch.full((B,), -1e9, device=dev, dtype=dt)            # last update
        self.ball_seen = torch.full((B,), -1e9, device=dev, dtype=dt)
        self.ball_ok = torch.zeros(B, device=dev, dtype=torch.bool)
        self.rob = torch.zeros(B, R, 6, device=dev, dtype=dt)                 # x, y, phi, vx, vy, w
        self.rob_t = torch.full((B, R), -1e9, device=dev, dtype=dt)
        self.rob_ok = torch.zeros(B, R, device=dev, dtype=torch.bool)
        self.done_g = 0                                       # global steps whose frames are delivered and tracked

    def reset(self, env_ids):
        """a new episode in these envs: the tracker forgets them (frames of the old episode are dropped)."""
        self.ep[env_ids] += 1
        self.ball_ok[env_ids] = False
        self.rob_ok[env_ids] = False
        self.ball_t[env_ids] = -1e9
        self.ball_seen[env_ids] = -1e9
        self.rob_t[env_ids] = -1e9

    def record(self, ball, rob, k):
        """the true state after one control step: ball (B, 3), robots (B, R, 3), the envs' step counters k (B,)."""
        i = self.g % self.H
        self.ring_ball[i] = ball
        self.ring_rob[i] = rob
        self.ring_k[i] = k
        self.ring_ep[i] = self.ep
        self.g += 1

    @staticmethod
    def captured(k):
        """a frame is captured after control step k (10 ms steps, 15 ms ticks): at k = 0 and whenever a tick passed"""
        return (k == 0) | ((2 * k) // 3 != (2 * (k - 1)) // 3)

    def _ground(self, b):
        """a ball in the air as SSL-Vision reports it: the nearest camera's ray through it meets the carpet"""
        p = self.p
        d = ((b[:, None, :2] - self.cam[None]) ** 2).sum(-1)
        c = self.cam[d.argmin(1)]
        hz = torch.clamp(b[:, 2] - p.ball_r, min=0.0, max=0.9 * p.cam_h)
        f = (p.cam_h / (p.cam_h - hz)).unsqueeze(-1)
        return (b[:, :2] - c) * f + c

    def update(self):
        """deliver and track every frame captured at least vision_delay_steps steps ago (call after record())."""
        p, w = self.p, self.w
        last = self.g - 1 - p.vision_delay_steps              # the newest global step whose frame is delivered
        gen = w.gen
        while self.done_g <= last:
            gi = self.done_g
            self.done_g += 1
            if gi < 0 or self.g - gi > self.H:
                continue
            i = gi % self.H
            k = self.ring_k[i]
            valid = (self.ring_ep[i] == self.ep) & (k >= 0) & self.captured(k)
            t = k.to(w.dtype) * p.control_dt
            b = self.ring_ball[i]
            n = torch.randn(w.B, 2, generator=gen, device=w.device, dtype=w.dtype) * p.sd_ball
            meas = self._ground(b) + n
            seen = valid & (torch.rand(w.B, generator=gen, device=w.device, dtype=w.dtype) > p.miss_ball)
            # the ball's alpha-beta filter (gate 0.5 m around the prediction; else a new track)
            dtb = torch.clamp(t - self.ball_t, min=1e-3)
            pred = self.ball[:, :2] + self.ball[:, 2:] * dtb.unsqueeze(-1)
            e = meas - pred
            live = self.ball_ok & ((t - self.ball_seen) <= p.ball_lost_s)
            gate = live & (e.norm(dim=-1) < 0.5)
            upd = seen & gate
            newt = seen & ~gate
            nb = torch.cat([pred + p.track_alpha * e, self.ball[:, 2:] + p.track_beta * e / dtb.unsqueeze(-1)], -1)
            fresh = torch.cat([meas, torch.zeros_like(meas)], -1)
            self.ball = torch.where(upd.unsqueeze(-1), nb, torch.where(newt.unsqueeze(-1), fresh, self.ball))
            self.ball_t = torch.where(seen, t, self.ball_t)
            self.ball_seen = torch.where(seen, t, self.ball_seen)
            self.ball_ok = (self.ball_ok | seen) & ~(valid & ~seen & ((t - self.ball_seen) > p.ball_lost_s))
            # robots
            r = self.ring_rob[i]
            nr = torch.randn(w.B, w.R, 3, generator=gen, device=w.device, dtype=w.dtype)
            m = r + nr * torch.tensor([p.sd_robot, p.sd_robot, p.sd_phi], device=w.device, dtype=w.dtype)
            vr = valid.unsqueeze(1).expand(-1, w.R)
            dtr = torch.clamp(t.unsqueeze(1) - self.rob_t, min=1e-3)
            old = self.rob_ok & ((t.unsqueeze(1) - self.rob_t) <= 0.5)
            pr = self.rob[..., :3] + self.rob[..., 3:] * dtr.unsqueeze(-1)
            er = m - pr
            er[..., 2] = torch.atan2(torch.sin(er[..., 2]), torch.cos(er[..., 2]))
            tr = torch.cat([pr + p.track_alpha * er, self.rob[..., 3:] + p.track_beta * er / dtr.unsqueeze(-1)], -1)
            fr = torch.cat([m, torch.zeros_like(m)], -1)
            self.rob = torch.where((vr & old).unsqueeze(-1), tr, torch.where((vr & ~old).unsqueeze(-1), fr, self.rob))
            self.rob_t = torch.where(vr, t.unsqueeze(1).expand(-1, w.R), self.rob_t)
            self.rob_ok = self.rob_ok | vr

    def tracked(self, now_k):
        """the tracker's estimate extrapolated to its last update (TrackedFrame semantics: pos at the frame time plus
        vel x the time since the update), per env: ball (B, 4) x, y, vx, vy; ball_ok (B,); robots (B, R, 6)."""
        return self.ball, self.ball_ok, self.rob, self.rob_ok
