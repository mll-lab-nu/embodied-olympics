"""TwinWorld: N independent SSL games in batched torch tensors (GPU or CPU), 2-D plus the ball's height.

One step = one 10 ms control step of the official world (sim/world.py). Inside it:
  1. the RobotCommand of every robot that got one this step replaces its previous command (the official firmware:
     World._radio); a command lapses after the firmware timeout (body.toml [drive] command_timeout_s): the base brakes
     to rest, the dribbler stops, the kicker is disarmed;
  2. every robot's setpoint generator advances one step in the velocity mode: a line-by-line port of
     bodies/servo.py PlanarBase.step on RatePlanarBase.vel_reference (bodies/ssl_robot/body.py), the same limits and
     laws (speed on the norm, acceleration, braking within one grip, jerk; yaw rate, acceleration, jerk). The robot IS
     its setpoint (the official world's 1 kHz PD follows it within millimetres; the twin has no PD);
  3. robot-robot contact (equal masses, inelastic along the normal), walls and goals (the robot is a 0.089 m disc);
  4. ball_substeps sub-steps for the ball, with the robots interpolated along the control step: the dribbler's capped
     grip (bodies/ssl_robot/assist.py, the same engagement and release rules and the force cap), the kicker (armed by
     a command when the capacitor holds enough, fires when the ball is in the break beam; speed scatter and direction
     scatter as declared; flat or chip at the fixed angle), the ball's sliding -> rolling friction with an explicit
     rolling velocity (solid sphere: a kicked ball starts rolling at 5/7 of its speed), the flight and bounce of a
     chipped ball, ball-robot contact (the hull: a disc cut by the front chord; the dribbler opening where the ball
     rests at the bar), the walls and the goals (foam inside);
  5. the minimal referee: goal (the ball fully in, below the goal's height; a chip higher than 0.15 m since the last
     touch does not score), ball out (throw-in / goal kick / corner positions of the game controller), the last touch,
     counters for crashes (> 1.5 m/s relative speed) and kicks over 6.5 m/s.

Everything is in the world frame (blue attacks +x, the first half's ends; the twin has no half time). Commands are in
each robot's own frame, as RobotControl's local_velocity. Shapes: B envs, R = n_blue + n_yellow robots (blue first;
by default the match's 11 v 11).
"""
from __future__ import annotations

import math

import torch

from . import params as P

TEAM_BLUE, TEAM_YELLOW = 0, 1


def _norm(v, eps=0.0):
    return torch.sqrt((v * v).sum(-1) + eps)


def _rot(c, s, v):
    """rotate (..., 2) by the angle with cos c, sin s"""
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def _rot_t(c, s, v):
    """rotate by minus the angle"""
    return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)


def _clipn(v, lim):
    """clip the vector's length to lim (bodies/servo.py _clipn, norm)"""
    n = _norm(v)
    scale = torch.where(n > lim, lim / n.clamp_min(1e-12), torch.ones_like(n))
    return v * scale.unsqueeze(-1)


def _sqrt_ctrl(err, k, d):
    """bodies/limits.py _sqrt_ctrl, elementwise"""
    lin = d / (k * k)
    a = err.abs()
    return torch.where(a <= lin, k * err, torch.sign(err) * torch.sqrt(torch.clamp(2.0 * d * (a - 0.5 * lin), min=0.0)))


def _sqrtn(err, k, d):
    """bodies/servo.py _sqrtn, norm: the sqrt law on the vector's length along its direction"""
    n = _norm(err)
    mag = _sqrt_ctrl(n, k, d)
    return torch.where((n > 0).unsqueeze(-1), err / n.clamp_min(1e-30).unsqueeze(-1) * mag.unsqueeze(-1),
                       torch.zeros_like(err))


class TwinWorld:
    def __init__(self, num_envs: int, n_blue: int | None = None, n_yellow: int | None = None, device="cpu",
                 dtype=torch.float32, seed: int = 0, params: P.TwinParams | None = None, division: str = "A",
                 ball_substeps: int = 5, kick_noise: bool = True):
        """n_blue, n_yellow: the robots per team, by default the match's (the division's team size: 11 v 11 in
        Division A); 0 to the team size each can be set, at least one robot."""
        self.p = p = params or P.load(division, ball_substeps)
        self.B = int(num_envs)
        self.nb = p.max_robots if n_blue is None else int(n_blue)
        self.ny = p.max_robots if n_yellow is None else int(n_yellow)
        self.R = self.nb + self.ny
        if self.R < 1 or self.nb > p.max_robots or self.ny > p.max_robots:
            raise ValueError(f"team sizes 0..{p.max_robots}, at least one robot")
        self.device, self.dtype = torch.device(device), dtype
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))
        self.kick_noise = bool(kick_noise)
        self.dt = p.control_dt
        self.n_sp = max(1, int(round(p.control_dt / p.setpoint_dt)))
        self.team = torch.tensor([TEAM_BLUE] * self.nb + [TEAM_YELLOW] * self.ny, device=self.device)
        z = lambda *s: torch.zeros(*s, device=self.device, dtype=dtype)  # noqa: E731
        B, R = self.B, self.R
        # robots: the body (rp, ryaw, avel world, aw) and its setpoint generator (gp, gyaw; rv, ra body-frame velocity /
        # acceleration and rw, rwd yaw rate / acceleration, as PlanarBase keeps them); the PD follows the setpoint
        self.rp, self.ryaw, self.avel, self.aw = z(B, R, 2), z(B, R), z(B, R, 2), z(B, R)
        self.gp, self.gyaw = z(B, R, 2), z(B, R)
        self.rv, self.ra, self.rw, self.rwd = z(B, R, 2), z(B, R, 2), z(B, R), z(B, R)
        self.resyncs = torch.zeros(B, dtype=torch.long, device=self.device)
        self.on = torch.ones(B, R, dtype=torch.bool, device=self.device)
        # the current command of each robot (RobotCommand semantics)
        self.cmd_v, self.cmd_w = z(B, R, 2), z(B, R)
        self.cmd_kick, self.cmd_rpm = z(B, R), z(B, R)
        self.cmd_chip = torch.zeros(B, R, dtype=torch.bool, device=self.device)
        self.armed = torch.zeros(B, R, dtype=torch.bool, device=self.device)
        self.cmd_age = torch.full((B, R), 1e9, device=self.device, dtype=dtype)   # no command yet: lapsed
        self.charge = torch.ones(B, R, device=self.device, dtype=dtype)
        self.grip = torch.zeros(B, R, dtype=torch.bool, device=self.device)
        self.kick_t = torch.full((B, R), -1.0, device=self.device, dtype=dtype)   # a discharge on its way (s left)
        self.kick_spd = z(B, R)
        self.kick_isch = torch.zeros(B, R, dtype=torch.bool, device=self.device)
        # the ball: position, velocity, rolling velocity (R x spin: the velocity at which it would roll without slip)
        self.bp, self.bv, self.bu = z(B, 3), z(B, 3), z(B, 2)
        self.bp[:, 2] = p.ball_r
        self.t = z(B)
        self.k = torch.zeros(B, dtype=torch.long, device=self.device)
        self.score = torch.zeros(B, 2, dtype=torch.long, device=self.device)
        self.last_touch = torch.full((B,), -1, dtype=torch.long, device=self.device)   # robot index
        self.zmax_since_touch = z(B)
        self.goal_latch = torch.zeros(B, dtype=torch.bool, device=self.device)   # the ball is in a goal already
        self.bwz = z(B)                                          # the ball's spin about the vertical x r
        self.hull_prev = torch.zeros(B, R, dtype=torch.bool, device=self.device)   # in contact with a hull
        self.pair_contact = torch.zeros(B, R, R, dtype=torch.bool, device=self.device)
        self.crashes = torch.zeros(B, dtype=torch.long, device=self.device)
        self.overspeed = torch.zeros(B, dtype=torch.long, device=self.device)
        self.kicks = torch.zeros(B, R, dtype=torch.long, device=self.device)
        self.touch = torch.zeros(B, R, dtype=torch.bool, device=self.device)    # robot touched the ball this step
        self._boxes()
        self._rest = torch.tensor([p.x_ball_rest, 0.0], device=self.device, dtype=dtype)
        self._kp = torch.tensor(p.kp_base, device=self.device, dtype=dtype)
        self._kd = torch.tensor(p.kd_base, device=self.device, dtype=dtype)
        self._M = torch.tensor([p.mass, p.mass, p.yaw_inertia], device=self.device, dtype=dtype)
        self._umax = torch.tensor([p.drive_force, p.drive_force, p.drive_torque], device=self.device, dtype=dtype)
        self._noise = z(B, 2)
        self._compiled = None
        self._clone = False

    # ------------------------------------------------------------------------------------------- geometry
    def _boxes(self):
        """the goals as axis-aligned boxes (xmin, xmax, ymin, ymax, height, foam side): back wall and two side walls
        per goal (sim/field.py _walls_and_goals); the outer walls are handled as planes."""
        p = self.p
        gb = p.goal_x0 + p.goal_d                        # the back wall's inner face (foam)
        hw = p.goal_w / 2
        rows = []
        for s in (1.0, -1.0):
            xa, xb = sorted((s * gb, s * (gb + p.goal_t)))
            rows.append((xa, xb, -hw - p.goal_t, hw + p.goal_t, p.goal_h))
            xa, xb = sorted((s * p.goal_x0, s * p.wall_x))
            rows.append((xa, xb, hw, hw + p.goal_t, p.goal_h))
            rows.append((xa, xb, -hw - p.goal_t, -hw, p.goal_h))
        self.boxes = torch.tensor(rows, device=self.device, dtype=self.dtype)        # (6, 5)
        self._box_rows = rows                                                       # host copies (no sync in a step)

    # ------------------------------------------------------------------------------------------- state
    def set_robots(self, env_ids, pose, vel_world=None):
        """teleport robots at rest (or moving at vel_world): pose (n, R, 3) world (x, y, yaw) for envs env_ids."""
        e = env_ids
        pose = pose.to(self.device, self.dtype)
        self.rp[e] = pose[..., :2]
        self.ryaw[e] = pose[..., 2]
        self.gp[e] = pose[..., :2]
        self.gyaw[e] = pose[..., 2]
        c, s = torch.cos(pose[..., 2]), torch.sin(pose[..., 2])
        if vel_world is None:
            self.rv[e] = 0.0
            self.rw[e] = 0.0
            self.avel[e] = 0.0
            self.aw[e] = 0.0
        else:
            vel_world = vel_world.to(self.device, self.dtype)
            self.rv[e] = _rot_t(c, s, vel_world[..., :2])
            self.rw[e] = vel_world[..., 2]
            self.avel[e] = vel_world[..., :2]
            self.aw[e] = vel_world[..., 2]
        self.ra[e] = 0.0
        self.rwd[e] = 0.0
        self.cmd_age[e] = 1e9
        self.armed[e] = False
        self.grip[e] = False
        self.kick_t[e] = -1.0
        self.pair_contact[e] = False

    def set_ball(self, env_ids, pos, vel=None, roll_vel=None):
        """place the ball: pos (n, 2 or 3), vel (n, 2 or 3) world; roll_vel: the rolling velocity (default: the ball
        rolls without slip, as a ball the referee places at rest or one already rolling)."""
        e = env_ids
        pos = pos.to(self.device, self.dtype)
        n = pos.shape[0]
        bp = torch.zeros(n, 3, device=self.device, dtype=self.dtype)
        bp[:, : pos.shape[1]] = pos
        if pos.shape[1] == 2:
            bp[:, 2] = self.p.ball_r
        bv = torch.zeros(n, 3, device=self.device, dtype=self.dtype)
        if vel is not None:
            vel = vel.to(self.device, self.dtype)
            bv[:, : vel.shape[1]] = vel
        self.bp[e], self.bv[e] = bp, bv
        self.bu[e] = bv[:, :2] if roll_vel is None else roll_vel.to(self.device, self.dtype)
        self.bwz[e] = 0.0
        self.hull_prev[e] = False
        self.grip[e] = False
        self.last_touch[e] = -1
        self.zmax_since_touch[e] = 0.0
        self.goal_latch[e] = False

    def reset_counters(self, env_ids):
        self.t[env_ids] = 0.0
        self.k[env_ids] = 0
        self.score[env_ids] = 0
        self.crashes[env_ids] = 0
        self.overspeed[env_ids] = 0
        self.kicks[env_ids] = 0
        self.charge[env_ids] = 1.0

    def robot_vel_world(self):
        """the bodies' velocity (world frame)"""
        return self.avel

    def _base_acc(self, u, yaw, w):
        """the base's accelerations under the actuators' generalised forces u (B, R, 3: x, y world, yaw): the official
        model's planar rigid body (slide x, slide y, hinge yaw at the robot's centre; mass m, its centre of mass c
        off the yaw axis in the base frame, the yaw diagonal I of the mass matrix; calib.json "model"):
        M(yaw) qdd = u + m w^2 c_w, M = [[m, 0, -m c_wy], [0, m, m c_wx], [-m c_wy, m c_wx, I]]."""
        p = self.p
        m, I = p.mass, p.yaw_inertia
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        cwx, cwy = cy * p.com_x - sy * p.com_y, sy * p.com_x + cy * p.com_y
        px, py = -m * cwy, m * cwx                                  # the coupling column
        bx = u[..., 0] + m * w * w * cwx
        by = u[..., 1] + m * w * w * cwy
        wdd = (u[..., 2] - (px * bx + py * by) / m) / (I - (px * px + py * py) / m)
        return torch.stack([(bx - px * wdd) / m, (by - py * wdd) / m, wdd], -1)

    def vel_body(self):
        """the bodies' velocity in their own frame (forward, left): what a robot's own sensors give (vel_body)"""
        return _rot_t(torch.cos(self.ryaw), torch.sin(self.ryaw), self.avel)

    # ------------------------------------------------------------------------------------------- commands
    def command(self, send, forward, left, angular, kick_speed, kick_angle, dribbler_speed):
        """RobotCommand for the robots with send (B, R) True (the others keep theirs, ageing): the same fields and units
        as the SSL simulation protocol (m/s, m/s, rad/s, m/s, deg, rpm). Values beyond the limits are held at them
        (status clipped, as the official firmware); returns the clipped mask (B, R)."""
        p = self.p
        send = send.to(self.device)
        v = torch.stack([forward, left], -1).to(self.device, self.dtype)
        w = angular.to(self.device, self.dtype)
        sp = _norm(v)
        clipped = (sp > p.speed) | (w.abs() > p.yaw_rate)
        v = _clipn(v, p.speed)
        w = w.clamp(-p.yaw_rate, p.yaw_rate)
        chip = kick_angle.to(self.device, self.dtype) > 0
        vmax = torch.where(chip, torch.full_like(w, p.chip_max), torch.full_like(w, p.flat_max))
        ks = kick_speed.to(self.device, self.dtype).clamp_min(0.0)
        clipped |= ks > vmax
        ks = torch.minimum(ks, vmax)
        rpm = dribbler_speed.to(self.device, self.dtype).clamp_min(0.0)
        clipped |= rpm > p.rpm_max
        rpm = rpm.clamp_max(p.rpm_max)
        s3 = send.unsqueeze(-1)
        self.cmd_v = torch.where(s3, v, self.cmd_v)
        self.cmd_w = torch.where(send, w, self.cmd_w)
        self.cmd_kick = torch.where(send, ks, self.cmd_kick)
        self.cmd_chip = torch.where(send, chip, self.cmd_chip)
        self.cmd_rpm = torch.where(send, rpm, self.cmd_rpm)
        # the kicker is armed by the command only if the capacitor holds enough now (Kicker.command: kicker_not_ready
        # leaves it unarmed until the next command)
        need = (ks / vmax) ** 2
        self.armed = torch.where(send, (ks > 0) & (self.charge + 1e-12 >= need), self.armed)
        self.cmd_age = torch.where(send, torch.zeros_like(self.cmd_age), self.cmd_age)
        return clipped & send

    # ------------------------------------------------------------------------------------------- generator
    def _generator(self, v_cmd_b, w_cmd):
        """bodies/servo.py PlanarBase.step in the velocity mode (RatePlanarBase.step_vel): the reference is placed
        where the position term vanishes, so the cascade is velocity -> acceleration -> jerk at the limits."""
        p = self.p
        dt = p.setpoint_dt
        V, A, J, Bk = p.speed, p.accel, p.jerk, p.brake
        Vg = V - J * dt * dt - A * dt
        v, a = self.rv, self.ra
        vc = _clipn(v_cmd_b, Vg)
        a_raw = _sqrtn(vc - v, p.kv, J)
        a_cmd = _clipn(a_raw, A)
        sp0 = _norm(v)
        moving = sp0 > 1e-6
        u = v / sp0.clamp_min(1e-12).unsqueeze(-1)
        ap = (a_raw * u).sum(-1)
        braking = moving & (ap < 0)
        ab = torch.maximum(ap, torch.full_like(ap, -Bk))
        side = torch.clamp(torch.sqrt(torch.clamp(Bk * Bk - ab * ab, min=0.0)), max=A)
        a_brk = ab.unsqueeze(-1) * u + _clipn(a_raw - ap.unsqueeze(-1) * u, side)
        a_cmd = torch.where(braking.unsqueeze(-1), a_brk, a_cmd)
        # the velocity guard along the motion
        sp = sp0
        ap2 = (a_cmd * u).sum(-1)
        cap = torch.sqrt(2.0 * J * torch.clamp(Vg - sp, min=0.0))
        over = (sp > 0) & (ap2 > cap)
        a_cmd = torch.where(over.unsqueeze(-1), a_cmd - (ap2 - cap).unsqueeze(-1) * u, a_cmd)
        j = _clipn((a_cmd - a) / dt, J)
        # yaw (one axis)
        Vy, Ay, Jy = p.yaw_rate, p.yaw_accel, p.yaw_jerk
        Vgy = Vy - Jy * dt * dt - Ay * dt
        wc = w_cmd.clamp(-Vgy, Vgy)
        aw = _sqrt_ctrl(wc - self.rw, p.kv, Jy).clamp(-Ay, Ay)
        room_up = torch.clamp(Vgy - self.rw, min=0.0)
        room_dn = torch.clamp(Vgy + self.rw, min=0.0)
        aw = torch.minimum(torch.maximum(aw, -torch.sqrt(2.0 * Jy * room_dn)), torch.sqrt(2.0 * Jy * room_up))
        jw = ((aw - self.rwd) / dt).clamp(-Jy, Jy)
        # integrate (PlanarBase.step)
        v_new = v + a * dt + 0.5 * j * dt * dt
        dp_b = v * dt + 0.5 * a * dt * dt + j * (dt ** 3 / 6.0)
        self.ra = a + j * dt
        yaw_mid = self.gyaw + 0.5 * self.rw * dt
        self.gp = self.gp + _rot(torch.cos(yaw_mid), torch.sin(yaw_mid), dp_b)
        self.rv = v_new
        self.gyaw = self.gyaw + self.rw * dt + 0.5 * self.rwd * dt * dt + jw * (dt ** 3 / 6.0)
        self.rw = self.rw + self.rwd * dt + 0.5 * jw * dt * dt
        self.rwd = self.rwd + jw * dt

    # ------------------------------------------------------------------------------------------- robot contacts
    def _robot_contacts(self):
        p = self.p
        r2 = 2.0 * p.robot_r
        vw = self.avel
        on = self.on
        if self.R > 1:
            d = self.rp.unsqueeze(2) - self.rp.unsqueeze(1)                     # (B, R, R, 2) i - j
            dist = _norm(d, 1e-12)
            eye = torch.eye(self.R, dtype=torch.bool, device=self.device)
            pair = (dist < r2) & ~eye & on.unsqueeze(2) & on.unsqueeze(1)
            n = d / dist.unsqueeze(-1)
            pen = torch.where(pair, r2 - dist, torch.zeros_like(dist))
            self.rp = self.rp + 0.5 * (pen.unsqueeze(-1) * n).sum(2)
            vrel = ((vw.unsqueeze(2) - vw.unsqueeze(1)) * n).sum(-1)              # > 0 separating
            appr = pair & (vrel < 0)
            dv = torch.where(appr, vrel, torch.zeros_like(vrel))
            vw = vw - 0.5 * (dv.unsqueeze(-1) * n).sum(2)
            new = pair & ~self.pair_contact
            crash = new & (-vrel > p.crash_dv)
            self.crashes += torch.triu(crash, 1).flatten(1).sum(1)
            self.pair_contact = pair
        # walls: the walled area (the robot's disc inside the walls' inner faces)
        lx, ly = p.wall_x - p.robot_r, p.wall_y - p.robot_r
        x, y = self.rp[..., 0], self.rp[..., 1]
        vx, vy = vw[..., 0], vw[..., 1]
        vx = torch.where(((x > lx) & (vx > 0)) | ((x < -lx) & (vx < 0)), torch.zeros_like(vx), vx)
        vy = torch.where(((y > ly) & (vy > 0)) | ((y < -ly) & (vy < 0)), torch.zeros_like(vy), vy)
        x, y = x.clamp(-lx, lx), y.clamp(-ly, ly)
        # the goals' walls (back and sides, sim/field.py; the robots are lower than the goals): a robot may enter the
        # goal mouth, never a wall
        for bx0, bx1, by0, by1, _ in self._box_rows:
            qx, qy = x.clamp(bx0, bx1), y.clamp(by0, by1)
            dx, dy = x - qx, y - qy
            dd = torch.sqrt(dx * dx + dy * dy + 1e-12)
            hit = dd < p.robot_r
            inside = dd < 1e-5
            thin_x = (bx1 - bx0) < (by1 - by0)
            cxb, cyb = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            nx = torch.where(inside, torch.sign(x - cxb) if thin_x else torch.zeros_like(dx), dx / dd)
            ny = torch.where(inside, torch.zeros_like(dy) if thin_x else torch.sign(y - cyb), dy / dd)
            push = torch.where(inside, p.robot_r + 0.5 * ((bx1 - bx0) if thin_x else (by1 - by0)), p.robot_r - dd)
            x = torch.where(hit, x + nx * push, x)
            y = torch.where(hit, y + ny * push, y)
            vn = vx * nx + vy * ny
            into = hit & (vn < 0)
            vx = torch.where(into, vx - vn * nx, vx)
            vy = torch.where(into, vy - vn * ny, vy)
        self.rp = torch.stack([x, y], -1)
        self.avel = torch.stack([vx, vy], -1)

    # ------------------------------------------------------------------------------------------- ball
    def _ball_robot_frame(self, rp, c, s):
        """the ball relative to each robot, robot frame: (B, R, 2)"""
        d = self.bp[:, None, :2] - rp
        return _rot_t(c, s, d)

    def _ball_substep(self, h, rp, c, s, vw, w, dribbling):
        p = self.p
        r = p.ball_r
        bz = self.bp[:, 2]
        low = (bz - r) < p.robot_h                                              # (B,) below the robots' tops
        rel = self._ball_robot_frame(rp, c, s)                                  # (B, R, 2)
        bx, by = rel[..., 0], rel[..., 1]
        # the ball's velocity relative to the robot's surface point under it, robot frame
        dpos = self.bp[:, None, :2] - rp
        vpt = vw + torch.stack([-w * dpos[..., 1], w * dpos[..., 0]], -1)        # world
        vrel_b = _rot_t(c, s, self.bv[:, None, :2] - vpt)
        # the break beam: the ball's cross-section at the beam's height crosses the beam between the dribbler's sides
        zc = (bz - p.beam_h).unsqueeze(1)
        rr = torch.sqrt(torch.clamp(r * r - zc * zc, min=0.0))
        # (the ray between the side walls: a ball off the opening crosses it with its edge)
        by_out = (by.abs() - p.cavity_hw).clamp_min(0.0)
        beam = ((bx - p.beam_x) ** 2 + by_out ** 2 < rr * rr) & self.on
        # ---- the dribbler's capped grip (assist.py)
        if p.grip_on:
            vb_body = _rot_t(c, s, vw)
            gr = self.grip & dribbling & self.on
            rel_sp = _norm(vrel_b)
            free = ~self.grip.any(1, keepdim=True)
            cand = dribbling & beam & (rel_sp <= p.grip_catch) & free
            first = cand & (torch.cumsum(cand.long(), 1) == 1)
            gr = gr | first
            gr = gr & ~(vb_body[..., 0] < -p.grip_back) & ~(vb_body[..., 1].abs() > p.grip_side) & \
                ~(w.abs() > p.grip_turn)
            e = rel - self._rest
            gr = gr & ~(e[..., 0] > p.grip_zone) & ~(e[..., 1].abs() > p.grip_zone) & \
                ~((bz - r) > 0.01).unsqueeze(1)
            f = -p.grip_k * e - p.grip_c * vrel_b
            f = _clipn(f, p.grip_force)
            f = torch.where(gr.unsqueeze(-1), f, torch.zeros_like(f))
            acc = _rot(c, s, f).sum(1) / p.ball_m                               # (B, 2)
            self.bv[:, :2] = self.bv[:, :2] + acc * h
            self.bu = self.bu + acc * h                                         # held at the bar: no slip from it
            self.grip = gr
        # ---- the kicker (kicker.py): an armed robot discharges when the ball is in its beam; the part reaches the ball
        # after the solenoid's soft range (kick_delay_*), then the ball leaves along the robot's heading
        fire = self.armed & beam & self.on & low.unsqueeze(1) & (self.kick_t < 0)
        vmax = torch.where(self.cmd_chip, torch.full_like(self.cmd_kick, p.chip_max),
                           torch.full_like(self.cmd_kick, p.flat_max))
        need = (self.cmd_kick / vmax) ** 2
        self.charge = torch.where(fire, (self.charge - p.use_max * need).clamp_min(0.0), self.charge)
        n1, n2 = self._noise[:, 0:1], self._noise[:, 1:2]                     # drawn once per step (step())
        self.kick_spd = torch.where(fire, self.cmd_kick * (1.0 + p.kick_sigma_rel * n1), self.kick_spd)
        self.kick_isch = torch.where(fire, self.cmd_chip, self.kick_isch)
        delay = torch.where(self.cmd_chip, torch.full_like(self.kick_t, p.kick_delay_chip),
                            torch.full_like(self.kick_t, p.kick_delay_flat))
        self.kick_t = torch.where(fire, delay, self.kick_t)
        self.armed = self.armed & ~fire                                         # one kick per command
        self.grip = self.grip & ~fire                                           # the grip lets go at a discharge
        self.kicks += fire.long()
        pend = self.kick_t >= 0
        self.kick_t = torch.where(pend, self.kick_t - h, self.kick_t)
        strike = pend & (self.kick_t < 0)                                       # the part meets the ball now
        wf = p.cavity_hw - 0.001                                                # the plunger's half width (body.py)
        near = (by.abs() < wf + 0.95 * r) & (bx > p.front - r) & (bx < p.x_ball_rest + 0.03) & low.unsqueeze(1)
        hitk = strike & near
        hitk = hitk & (torch.cumsum(hitk.long(), 1) == 1)
        any_kick = hitk.any(1)
        kf = hitk.to(self.dtype)
        sp = (self.kick_spd * kf).sum(1)
        chip = (self.kick_isch & hitk).any(1)
        yaw = (self.ryaw * kf).sum(1) + p.kick_sigma_dir * n2[:, 0]
        hs = torch.where(chip, sp * math.cos(p.chip_angle), sp)
        vz = torch.where(chip, sp * math.sin(p.chip_angle), torch.zeros_like(sp))
        vbase = (vpt * kf.unsqueeze(-1)).sum(1)
        # a ball whose centre is beyond the plunger's width meets the plunger's edge: the contact normal, and with it the
        # ball's direction, turns outwards (the line from the edge, at the end of the soft range, to the ball's centre,
        # which the soft contact lets sink); the speed along it is the part's times its cosine
        x_edge = p.x_ball_min - r + p.soft_travel
        edge = torch.atan2((by.abs() - wf).clamp_min(0.0), (bx - x_edge).clamp_min(1e-4))
        th_e = (edge * torch.sign(by) * kf).sum(1)
        hs = hs * torch.cos(th_e)
        yaw = yaw + th_e
        dirn = torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)
        # along the part's motion the ball leaves at the part's speed; across it only the face's friction acts (Coulomb
        # at the contact point: at most mu x the normal impulse, at most what makes a solid sphere roll on the face,
        # 2/7 of the slip), so a ball meeting the plunger sideways keeps most of that motion
        tdir = torch.stack([-dirn[:, 1], dirn[:, 0]], -1)
        vrel = self.bv[:, :2] - vbase
        vrel_t = (vrel * tdir).sum(-1)
        slip_k = vrel_t - self.bwz
        jn_k = (hs - (vrel * dirn).sum(-1)).clamp_min(0.0)
        jt_k = -torch.minimum(p.mu_face * jn_k, slip_k.abs() / 3.5) * torch.sign(slip_k)
        vnew = vbase + hs.unsqueeze(-1) * dirn + (vrel_t + jt_k).unsqueeze(-1) * tdir
        self.bwz = torch.where(any_kick, self.bwz - 2.5 * jt_k, self.bwz)
        k2 = any_kick.unsqueeze(-1)
        self.bv[:, :2] = torch.where(k2, vnew, self.bv[:, :2])
        self.bv[:, 2] = torch.where(any_kick, vz, self.bv[:, 2])
        # the spin: the flat plunger adds none (the ball keeps its own), the chip shovel adds a backspin (chip_spin,
        # calibrated)
        spin = self.bu - torch.where(chip, p.chip_spin * hs, torch.zeros_like(hs)).unsqueeze(-1) * dirn
        self.bu = torch.where(k2, spin, self.bu)
        self.overspeed += (any_kick & (_norm(torch.stack([hs, vz], -1)) > p.ball_speed_max)).long()
        self.last_touch = torch.where(any_kick, hitk.long().argmax(1), self.last_touch)
        self.zmax_since_touch = torch.where(any_kick, torch.zeros_like(self.zmax_since_touch), self.zmax_since_touch)
        # ---- the ball's motion: flight, bounce, sliding and rolling friction
        vz = self.bv[:, 2]
        air = (self.bp[:, 2] > r + 1e-5) | (vz > 1e-6)
        vz = torch.where(air, vz - p.g * h, vz)
        z = torch.where(air, self.bp[:, 2] + vz * h, self.bp[:, 2])
        land = air & (z < r) & (vz < 0)
        vimp = torch.where(land, -vz, torch.zeros_like(vz))
        vz = torch.where(land, p.e_ground * vimp, vz)
        vz = torch.where(land & (vz < 2.0 * p.g * h), torch.zeros_like(vz), vz)   # too slow to hop again
        z = torch.where(land, torch.full_like(z, r), z)
        on_ground = ~air | (land & (vz == 0))
        z = torch.where(on_ground, torch.full_like(z, r), z)
        vz = torch.where(on_ground, torch.zeros_like(vz), vz)
        vh, u = self.bv[:, :2], self.bu
        slip = vh - u
        ns = _norm(slip)
        sh = slip / ns.clamp_min(1e-12).unsqueeze(-1)
        # the bounce's friction impulse (per unit mass) on the slip: at most mu (1 + e) v_impact, at most what stops it
        dv_b = torch.minimum(p.mu_bounce * (1.0 + p.e_ground) * vimp, ns)
        dv_b = torch.where(land, dv_b, torch.zeros_like(dv_b))
        ground = ~air | land
        dv_s = torch.where(ground & ~land, torch.full_like(ns, p.slide_decel * h), torch.zeros_like(ns))
        sliding = ground & ~land & (ns > 3.5 * p.slide_decel * h)
        dv = torch.where(sliding, dv_s, dv_b)
        vh = vh - dv.unsqueeze(-1) * sh
        u = u + 2.5 * dv.unsqueeze(-1) * sh
        over = land & (((vh - u) * sh).sum(-1) < 0)                             # a bounce does not reverse the slip
        u = torch.where(over.unsqueeze(-1), vh, u)
        rolling = ground & ~land & ~sliding
        vroll = (5.0 * vh + 2.0 * u) / 7.0                                     # no slip, angular momentum about the contact
        spd = _norm(vroll)
        spd_new = torch.clamp(spd - p.roll_decel * h, min=0.0)
        vroll = vroll * (spd_new / spd.clamp_min(1e-12)).unsqueeze(-1)
        vh = torch.where(rolling.unsqueeze(-1), vroll, vh)
        u = torch.where(rolling.unsqueeze(-1), vroll, u)
        xy = self.bp[:, :2] + vh * h
        self.bp = torch.cat([xy, z.unsqueeze(-1)], -1)
        self.bv = torch.cat([vh, vz.unsqueeze(-1)], -1)
        self.bu = u
        # ---- ball-robot contact (after the move), the robots at the sub-step's end
        rel = self._ball_robot_frame(rp, c, s)
        bx, by = rel[..., 0], rel[..., 1]
        nb = _norm(rel, 1e-12)
        cos_c = p.front / p.robot_r                                             # the arc ends where x = front
        y_front = math.sqrt(p.robot_r ** 2 - p.front ** 2)
        # the kicker face: at the coverage stop, or after a discharge on its way out under the coil's soft force (the
        # travel to the strong range, soft_travel_m in kick_delay_flat: constant acceleration)
        pend_f = (self.kick_t >= 0) & ~self.kick_isch
        tau = ((p.kick_delay_flat - self.kick_t) / p.kick_delay_flat).clamp(0.0, 1.0)
        out_f = torch.where(pend_f, p.soft_travel * tau * tau, torch.zeros_like(tau))
        v_part = torch.where(pend_f, 2.0 * p.soft_travel * tau / p.kick_delay_flat, torch.zeros_like(tau))
        x_face = torch.where(by.abs() < p.cavity_hw, p.x_ball_min - r + out_f, torch.full_like(bx, p.front))
        on_arc = bx <= nb * cos_c
        on_face = ~on_arc & (by.abs() <= y_front)
        cx = torch.full_like(bx, p.front)
        cy = torch.sign(by) * y_front
        dcx, dcy = bx - cx, by - cy
        dcorner = torch.sqrt(dcx * dcx + dcy * dcy + 1e-12)
        dist = torch.where(on_arc, nb - p.robot_r, torch.where(on_face, bx - x_face, dcorner))
        nx = torch.where(on_arc, bx / nb, torch.where(on_face, torch.ones_like(bx), dcx / dcorner))
        ny = torch.where(on_arc, by / nb, torch.where(on_face, torch.zeros_like(by), dcy / dcorner))
        pen = r - dist
        hit = (pen > 0) & self.on & ((self.bp[:, 2] - r) < p.robot_h).unsqueeze(1)
        if True:
            n_w = _rot(c, s, torch.stack([nx, ny], -1))
            dpos = self.bp[:, None, :2] - rp
            vpt = vw + torch.stack([-w * dpos[..., 1], w * dpos[..., 0]], -1)
            vn = ((self.bv[:, None, :2] - vpt) * n_w).sum(-1)
            cav = on_face & (by.abs() < p.cavity_hw)                # the kicker face in the dribbler opening
            soft = hit & ~cav if p.hull_soft else torch.zeros_like(hit)
            rigid = hit & ~soft & ~cav
            e = torch.full_like(vn, p.e_hull)
            # the hull without its model: an impulse with the measured restitution
            push = (rigid.to(self.dtype) * pen).unsqueeze(-1) * n_w
            dvn = torch.where(rigid & (vn < 0), -(1.0 + e) * vn, torch.zeros_like(vn))
            # the kicker face at rest: the official face's contact (solref time constant, critically damped), damping
            # implicit as its time constant is close to the 2 ms sub-step; it stops the ball at the rules' coverage
            cav_on = hit & cav
            vn_cav = v_part + (vn - v_part + h * p.face_d * p.face_k * pen) / (1.0 + h * p.face_d * p.face_b)
            dvn = dvn + torch.where(cav_on, (vn_cav - vn).clamp_min(0.0), torch.zeros_like(vn))
            # the hull: the official contact itself, a spring-damper on the penetration (the hull geoms' direct solref
            # (-k, -b) scaled by solimp's impedance d: the reference acceleration d (k pen - b v_n)), never pulling;
            # it lasts ~20 ms, so the normal follows the ball and the robot while they move and turn
            an = (p.hull_d * (p.hull_k * pen - p.hull_b * vn)).clamp_min(0.0)
            dvn = dvn + torch.where(soft, an * h, torch.zeros_like(an))
            self.bp[:, :2] = self.bp[:, :2] + push.sum(1)
            self.bv[:, :2] = self.bv[:, :2] + (dvn.unsqueeze(-1) * n_w).sum(1)
            t_w = torch.stack([-n_w[..., 1], n_w[..., 0]], -1)
            vt = ((self.bv[:, None, :2] - vpt) * t_w).sum(-1)
            # friction: Coulomb at the contact point, at most mu_hull (the hull owns the contact) x the normal
            # impulse; the slip includes the ball's spin about the vertical (bwz = r w_z), which the tangential
            # impulse spins up (2.5 x per unit mass: a solid sphere)
            slip = vt - self.bwz.unsqueeze(1)
            jt = -torch.minimum(p.mu_hull * dvn.clamp_min(0.0), slip.abs() / 3.5) * torch.sign(slip)
            jt = torch.where(soft, jt, torch.zeros_like(jt))
            # the rigid part (no hull model): the measured share of the tangential slip
            dvt_r = -torch.minimum(p.mu_hull * (1.0 + e) * (-vn).clamp_min(0.0), vt.abs() * p.hull_stick) * torch.sign(vt)
            jt = jt + torch.where(rigid & (vn < 0) & ~cav, dvt_r, torch.zeros_like(dvt_r))
            self.bv[:, :2] = self.bv[:, :2] + (jt.unsqueeze(-1) * t_w).sum(1)
            self.bwz = self.bwz - 2.5 * torch.where(soft, jt, torch.zeros_like(jt)).sum(1)
            # the spin towards the surface (spin_keep, measured on the official bounces): once, as a contact starts
            un = (self.bu.unsqueeze(1) * n_w).sum(-1)
            start = hit & (vn < 0) & ~self.hull_prev
            cut = torch.where(start & (un < 0), (1.0 - p.spin_keep) * un, torch.zeros_like(un))
            self.bu = self.bu - (cut.unsqueeze(-1) * n_w).sum(1)
            self.hull_prev = hit
            # the dribbler opening's side walls and their corners on the front chord (hull pieces wall_l, wall_r, the
            # same soft contact): a ball off the opening's centre line by more than w - r meets them while it also
            # meets the kicker face, and is pushed towards the middle
            rel2 = self._ball_robot_frame(rp, c, s)
            bx2, by2 = rel2[..., 0], rel2[..., 1]
            inside = (by2.abs() < p.cavity_hw) & (bx2 > p.x_cav)
            sg = torch.where(by2 >= 0, torch.ones_like(by2), -torch.ones_like(by2))
            ex, ey = (bx2 - p.front).clamp_min(0.0), by2 - sg * p.cavity_hw
            d2 = torch.sqrt(ex * ex + ey * ey + 1e-12)
            pen2 = r - d2
            hit2 = inside & (pen2 > 0) & self.on & ((self.bp[:, 2] - r) < p.robot_h).unsqueeze(1)
            n2 = _rot(c, s, torch.stack([ex / d2, ey / d2], -1))
            vn2 = ((self.bv[:, None, :2] - vpt) * n2).sum(-1)
            an2 = (p.hull_d * (p.hull_k * pen2 - p.hull_b * vn2)).clamp_min(0.0)
            dv2 = torch.where(hit2, an2 * h, torch.zeros_like(an2))
            self.bv[:, :2] = self.bv[:, :2] + (dv2.unsqueeze(-1) * n2).sum(1)
            t2 = torch.stack([-n2[..., 1], n2[..., 0]], -1)
            slip2 = ((self.bv[:, None, :2] - vpt) * t2).sum(-1) - self.bwz.unsqueeze(1)
            jt2 = -torch.minimum(p.mu_hull * dv2, slip2.abs() / 3.5) * torch.sign(slip2)
            jt2 = torch.where(hit2, jt2, torch.zeros_like(jt2))
            self.bv[:, :2] = self.bv[:, :2] + (jt2.unsqueeze(-1) * t2).sum(1)
            self.bwz = self.bwz - 2.5 * jt2.sum(1)
            hit = hit | hit2
            self.touch |= hit
            anyhit = hit.any(1)
            self.last_touch = torch.where(anyhit, hit.long().argmax(1), self.last_touch)
            self.zmax_since_touch = torch.where(anyhit, torch.zeros_like(self.zmax_since_touch),
                                                self.zmax_since_touch)
        if p.grip_on:
            # a ball held at the spinning bar rolls (the bar sets its spin): no slip when it is let go
            self.bu = torch.where(self.grip.any(1, keepdim=True), self.bv[:, :2], self.bu)
            self.touch |= self.grip
            g_any = self.grip.any(1)
            self.last_touch = torch.where(g_any, self.grip.long().argmax(1), self.last_touch)
        # ---- walls and goals
        self._ball_walls()
        self.zmax_since_touch = torch.maximum(self.zmax_since_touch, self.bp[:, 2] - r)

    def _ball_walls(self):
        p = self.p
        r = p.ball_r
        x, y, z = self.bp[:, 0], self.bp[:, 1], self.bp[:, 2]
        vx, vy = self.bv[:, 0], self.bv[:, 1]
        under = (z - r) < p.wall_h
        lx, ly = p.wall_x - r, p.wall_y - r
        hx = under & (x.abs() > lx) & (vx * torch.sign(x) > 0)
        hy = under & (y.abs() > ly) & (vy * torch.sign(y) > 0)
        fx = torch.minimum(p.mu_bounce * (1.0 + p.e_wall) * vx.abs(), vy.abs()) * torch.sign(vy)
        fy = torch.minimum(p.mu_bounce * (1.0 + p.e_wall) * vy.abs(), vx.abs()) * torch.sign(vx)
        vy = torch.where(hx, vy - fx, vy)
        vx = torch.where(hy, vx - fy, vx)
        vx = torch.where(hx, -p.e_wall * vx, vx)
        vy = torch.where(hy, -p.e_wall * vy, vy)
        ux = torch.where(hx, p.spin_keep * self.bu[:, 0], self.bu[:, 0])
        uy = torch.where(hy, p.spin_keep * self.bu[:, 1], self.bu[:, 1])
        self.bu = torch.stack([ux, uy], -1)
        x = torch.where(under, x.clamp(-lx, lx), x)
        y = torch.where(under, y.clamp(-ly, ly), y)
        # goal boxes
        bxs = self.boxes
        X, Y, Z = x.unsqueeze(1), y.unsqueeze(1), z.unsqueeze(1)
        qx = torch.maximum(torch.minimum(X, bxs[:, 1]), bxs[:, 0])
        qy = torch.maximum(torch.minimum(Y, bxs[:, 3]), bxs[:, 2])
        dx, dy = X - qx, Y - qy
        dd = torch.sqrt(dx * dx + dy * dy + 1e-12)
        hit = (dd < r) & ((Z - r) < bxs[:, 4])
        if True:
            nx, ny = dx / dd, dy / dd
            pen = torch.where(hit, r - dd, torch.zeros_like(dd))
            x = x + (pen * nx).sum(1)
            y = y + (pen * ny).sum(1)
            inside = (x.abs() > p.goal_x0) & (y.abs() < p.goal_w / 2)
            e = torch.where(inside, torch.full_like(x, p.e_foam), torch.full_like(x, p.e_wall)).unsqueeze(1)
            vn = vx.unsqueeze(1) * nx + vy.unsqueeze(1) * ny
            dvn = torch.where(hit & (vn < 0), -(1.0 + e) * vn, torch.zeros_like(vn))
            vx = vx + (dvn * nx).sum(1)
            vy = vy + (dvn * ny).sum(1)
            vt = -vx.unsqueeze(1) * ny + vy.unsqueeze(1) * nx
            dvt = torch.where(hit & (vn < 0), torch.minimum(p.mu_bounce * (1.0 + e) * (-vn).clamp_min(0.0), vt.abs())
                              * torch.sign(vt), torch.zeros_like(vt))
            vx = vx + (dvt * ny).sum(1)
            vy = vy - (dvt * nx).sum(1)
            un = self.bu[:, 0:1] * nx + self.bu[:, 1:2] * ny
            cut = torch.where(hit & (vn < 0) & (un < 0), (1.0 - p.spin_keep) * un, torch.zeros_like(un))
            self.bu = self.bu - torch.stack([(cut * nx).sum(1), (cut * ny).sum(1)], -1)
        self.bp = torch.stack([x, y, z], -1)
        self.bv = torch.stack([vx, vy, self.bv[:, 2]], -1)

    # ------------------------------------------------------------------------------------------- step
    STATE = ("rp", "ryaw", "avel", "aw", "gp", "gyaw", "resyncs", "rv", "ra", "rw", "rwd", "on", "cmd_v", "cmd_w", "cmd_kick", "cmd_rpm", "cmd_chip", "armed",
             "cmd_age", "charge", "grip", "kick_t", "kick_spd", "kick_isch", "bp", "bv", "bu", "t", "k", "score", "last_touch", "zmax_since_touch", "goal_latch", "bwz", "hull_prev",
             "pair_contact", "crashes", "overspeed", "kicks", "touch")

    CMD = ("send", "forward", "left", "angular", "kick_speed", "kick_angle", "dribbler_speed")

    def capture(self, n_steps: int = 1, with_command: bool = True):
        """CUDA graph of (one command +) n_steps control steps: replay() runs them as one launch (no compiler needed;
        the eager step's arithmetic exactly). The state stays in static buffers; set_robots / set_ball / command keep
        working between replays (they write into the same buffers). Returns self."""
        if self.device.type != "cuda":
            raise ValueError("capture(): CUDA only (on the CPU the eager step is what runs)")
        B, R = self.B, self.R
        z = lambda *s, dt=self.dtype: torch.zeros(*s, device=self.device, dtype=dt)  # noqa: E731
        self._static = {n: getattr(self, n).clone() for n in self.STATE}
        self._cmd_in = dict(send=z(B, R, dt=torch.bool), forward=z(B, R), left=z(B, R), angular=z(B, R),
                            kick_speed=z(B, R), kick_angle=z(B, R), dribbler_speed=z(B, R))
        self._noise_in = z(n_steps, B, 2)
        self.hist_ball = z(n_steps, B, 3)                 # the ball and the robots after each of the n_steps (vision)
        self.hist_rob = z(n_steps, B, R, 3)
        self.hist_k = z(n_steps, B, dt=torch.long)
        self._flags_out = dict(goal=z(B, dt=torch.long), out=z(B, dt=torch.bool), invalid_goal=z(B, dt=torch.bool))
        self._n_graph, self._graph_cmd = int(n_steps), bool(with_command)

        def body():
            for n, t in self._static.items():
                setattr(self, n, t)
            if self._graph_cmd:
                self.command(**self._cmd_in)
            goal = torch.zeros(B, device=self.device, dtype=torch.long)
            out = torch.zeros(B, device=self.device, dtype=torch.bool)
            inv = torch.zeros(B, device=self.device, dtype=torch.bool)
            for i in range(self._n_graph):
                self._noise = self._noise_in[i]
                f = self._step_impl()
                self.hist_ball[i].copy_(self.bp)
                self.hist_rob[i].copy_(torch.cat([self.rp, self.ryaw.unsqueeze(-1)], -1))
                self.hist_k[i].copy_(self.k)
                goal = torch.where(goal == 0, f["goal"], goal)
                out = out | f["out"]
                inv = inv | f["invalid_goal"]
            for n, t in self._static.items():
                t.copy_(getattr(self, n))
            self._flags_out["goal"].copy_(goal)
            self._flags_out["out"].copy_(out)
            self._flags_out["invalid_goal"].copy_(inv)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        saved = {n: getattr(self, n).clone() for n in self.STATE}
        with torch.cuda.stream(s):
            for _ in range(2):                         # warm-up (allocator, cuBLAS-free kernels)
                body()
        torch.cuda.current_stream().wait_stream(s)
        for n, t in self._static.items():               # the warm-up advanced the state: restore it
            t.copy_(saved[n])
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            body()
        for n, t in self._static.items():
            t.copy_(saved[n])
            setattr(self, n, t)
        return self

    def replay(self, **cmd):
        """run the captured graph: cmd = the RobotCommand tensors (send, forward, ...; required when captured with a
        command). Returns the flags of the n_steps (goal: the first goal, out / invalid_goal: any), static buffers:
        read them before the next replay."""
        for k in self.CMD if self._graph_cmd else ():
            self._cmd_in[k].copy_(cmd[k])
        if self.kick_noise:
            self._noise_in.normal_(generator=self.gen)
        self._graph.replay()
        for n, t in self._static.items():               # eager writes (set_robots ...) go to these same tensors
            setattr(self, n, t)
        return self._flags_out

    def compile(self, mode: str = "default"):
        """fuse the step with torch.compile (inductor; mode "reduce-overhead" adds CUDA graphs). The first steps compile
        (about a minute); the results are the eager step's up to float rounding."""
        def pure(noise, *state):
            for n, t in zip(self.STATE, state):
                setattr(self, n, t)
            self._noise = noise
            flags = self._step_impl()
            return tuple(getattr(self, n) for n in self.STATE), flags
        self._compiled = torch.compile(pure, mode=mode, fullgraph=True, dynamic=False)
        self._clone = False
        return self

    def step(self):
        """one 10 ms control step (see _step_impl)."""
        if self.kick_noise:
            noise = torch.randn(self.B, 2, generator=self.gen, device=self.device, dtype=self.dtype)
        else:
            noise = torch.zeros(self.B, 2, device=self.device, dtype=self.dtype)
        if self._compiled is None:
            self._noise = noise
            return self._step_impl()
        state, flags = self._compiled(noise, *(getattr(self, n) for n in self.STATE))
        for n, t in zip(self.STATE, state):
            setattr(self, n, t.clone() if self._clone else t)
        return {k: v.clone() for k, v in flags.items()} if self._clone else flags

    def _step_impl(self):
        """one 10 ms control step; returns the referee's flags for it: dict(goal (B,) +1 / -1 / 0 (the side of the
        goal the ball entered: +1 = the goal at +x, blue scored), out (B,) bool, invalid_goal (B,) bool)."""
        p = self.p
        lapsed = self.cmd_age >= p.cmd_timeout - 1e-9
        v_cmd = torch.where(lapsed.unsqueeze(-1), torch.zeros_like(self.cmd_v), self.cmd_v)
        w_cmd = torch.where(lapsed, torch.zeros_like(self.cmd_w), self.cmd_w)
        self.armed = self.armed & ~lapsed
        dribbling = (self.cmd_rpm > 0) & ~lapsed
        # the firmware's re-sync (Rig._step_begin): a body pushed off its setpoint by more than resync_m (or 0.2 rad)
        # restarts the generator from the measured state
        cb, sb = torch.cos(self.ryaw), torch.sin(self.ryaw)
        dyaw = torch.atan2(torch.sin(self.ryaw - self.gyaw), torch.cos(self.ryaw - self.gyaw))
        rs = (_norm(self.rp - self.gp) > p.resync_m) | (dyaw.abs() > 0.2)
        rs2 = rs.unsqueeze(-1)
        self.gp = torch.where(rs2, self.rp, self.gp)
        self.gyaw = torch.where(rs, self.ryaw, self.gyaw)
        self.rv = torch.where(rs2, _rot_t(cb, sb, self.avel), self.rv)
        self.ra = torch.where(rs2, torch.zeros_like(self.ra), self.ra)
        self.rw = torch.where(rs, self.aw, self.rw)
        self.rwd = torch.where(rs, torch.zeros_like(self.rwd), self.rwd)
        self.resyncs += rs.long().sum(1)
        # knots of the setpoint (world frame): before and after the generator's step
        q0 = torch.cat([self.gp, self.gyaw.unsqueeze(-1)], -1)
        v0 = torch.cat([_rot(torch.cos(self.gyaw), torch.sin(self.gyaw), self.rv), self.rw.unsqueeze(-1)], -1)
        for _ in range(self.n_sp):
            self._generator(v_cmd, w_cmd)
        q1 = torch.cat([self.gp, self.gyaw.unsqueeze(-1)], -1)
        v1 = torch.cat([_rot(torch.cos(self.gyaw), torch.sin(self.gyaw), self.rv), self.rw.unsqueeze(-1)], -1)
        self.touch = torch.zeros_like(self.touch)
        n = p.ball_substeps
        hs = self.dt / n
        H = self.dt
        npd = max(1, int(round(hs / p.physics_dt)))     # the PD at the official physics step (1 ms)
        hp = hs / npd
        for i in range(1, n + 1):
          for jj in range(1, npd + 1):
            # the body follows the setpoint (cubic Hermite between the knots, Rig._table) through the PD with the
            # acceleration feed-forward, each axis's force capped (bodies/servo.py Actuators); semi-implicit Euler
            sg = ((i - 1) * npd + jj) / (n * npd)
            s2, s3 = sg * sg, sg * sg * sg
            qs = (2 * s3 - 3 * s2 + 1) * q0 + (s3 - 2 * s2 + sg) * H * v0 + (-2 * s3 + 3 * s2) * q1 + (s3 - s2) * H * v1
            qds = ((6 * s2 - 6 * sg) * q0 + (3 * s2 - 4 * sg + 1) * H * v0 + (-6 * s2 + 6 * sg) * q1
                   + (3 * s2 - 2 * sg) * H * v1) / H
            qdds = ((12 * sg - 6) * q0 + (6 * sg - 4) * H * v0 + (-12 * sg + 6) * q1 + (6 * sg - 2) * H * v1) / (H * H)
            q = torch.cat([self.rp, self.ryaw.unsqueeze(-1)], -1)
            qd = torch.cat([self.avel, self.aw.unsqueeze(-1)], -1)
            u = self._kp * (qs - q) + self._kd * (qds - qd) + self._M * qdds
            u = torch.maximum(torch.minimum(u, self._umax), -self._umax)
            qd = qd + self._base_acc(u, q[..., 2], qd[..., 2]) * hp
            q = q + qd * hp
            self.rp, self.ryaw = q[..., :2], q[..., 2]
            self.avel, self.aw = qd[..., :2], qd[..., 2]
          self._ball_substep(hs, self.rp, torch.cos(self.ryaw), torch.sin(self.ryaw), self.avel, self.aw, dribbling)
        self._robot_contacts()
        # the referee
        x, y, z = self.bp[:, 0], self.bp[:, 1], self.bp[:, 2]
        in_goal = (x.abs() > p.out_x) & (y.abs() < p.goal_w / 2) & (z < p.goal_h) & (x.abs() < p.goal_x0 + p.goal_d)
        too_high = self.zmax_since_touch > p.goal_height_max
        goal = torch.where(in_goal & ~too_high & ~self.goal_latch, torch.sign(x).long(), torch.zeros_like(self.k))
        self.goal_latch = self.goal_latch | in_goal
        out = ((x.abs() > p.out_x) | (y.abs() > p.out_y)) & ~in_goal          # a ball in a goal is not out
        self.score[:, 0] += (goal > 0).long()
        self.score[:, 1] += (goal < 0).long()
        self.charge = (self.charge + p.charge_rate * self.dt).clamp_max(1.0)
        self.cmd_age = self.cmd_age + self.dt
        self.t = self.t + self.dt
        self.k += 1
        return dict(goal=goal, out=out, invalid_goal=in_goal & too_high)

    # ------------------------------------------------------------------------------------------- referee helpers
    def restart_position(self, env_ids=None):
        """where the ball goes after it left the field (sim/field.py throw_in_pos / goal_kick_pos /
        corner_kick_pos; the game controller's placementPos.go), from the crossing point and the last touch."""
        p = self.p
        x, y = self.bp[:, 0], self.bp[:, 1]
        off, offg, offda = 0.2, 1.0, 1.0
        mx, my = p.half_l - off, p.half_w - off
        lt = self.last_touch
        toucher_team = torch.where(lt >= 0, self.team[lt.clamp_min(0)], torch.full_like(lt, -1))
        attack = torch.where(toucher_team == TEAM_BLUE, 1.0, -1.0).to(self.dtype)       # +x for blue (half 1)
        sy = torch.where(y >= 0, 1.0, -1.0).to(self.dtype)
        sx = torch.where(x >= 0, 1.0, -1.0).to(self.dtype)
        goal_line = x.abs() > p.out_x
        own_line = (x * attack) < 0
        corner = goal_line & own_line & (toucher_team >= 0)
        tx = torch.where(goal_line, torch.where(corner, sx * mx, sx * (p.half_l - offg)), torch.clamp(x, -mx, mx))
        ty = torch.where(goal_line, sy * my, sy * my)
        # validateLocation: out of the defense areas
        max_x = p.half_l - p.da_depth - offda
        min_y = p.da_width / 2 + offda
        in_da = (tx.abs() > max_x) & (ty.abs() < min_y)
        move_x = (max_x - tx.abs()).abs() < (min_y - ty.abs()).abs()
        tx = torch.where(in_da & move_x, torch.sign(tx) * max_x, tx)
        ty = torch.where(in_da & ~move_x, torch.where(ty >= 0, 1.0, -1.0).to(self.dtype) * min_y, ty)
        return torch.stack([tx.clamp(-mx, mx), ty.clamp(-my, my)], -1)
