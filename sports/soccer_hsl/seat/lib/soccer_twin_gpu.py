"""soccer_twin_gpu: the match's soccer world on the GPU: thousands of copies of the M-Field with its goals, the ball
and the robots of both teams (by default the match's 3 v 3; the robots per team can be set), every robot driven
through the match's execution chain, on the GPU training kit's official twin (bodies/gpu/twin.py GpuTwin, MuJoCo
Warp). An optional Engineer tool.

Run it with the kit's Python, /opt/train/bin/python:

    import sys; sys.path.insert(0, "/opt/robot/lib")
    import soccer_twin_gpu as STG                   # imports torch first (the kit's import-order rule)
    tw = STG.SoccerTwin("booster_t1_23dof", num_envs=1024)   # cuda:0; the match's 3 v 3 (team_a=, team_b= set
                                                    # the robots per team: 1-3 and 0-3)
    st = tw.reset(kickoff="A")                      # the match's kick-off formation, the ball on the centre mark
    st = tw.step(rows)                              # rows (num_envs, robots, n_joints): one 20 ms control step for
                                                    # every robot of both teams -> the state (st["events"]: this step)
    tw.place_robots(env_ids, ["A2", "B1"], x, y, yaw)        # world frame; held 1 s like after a referee's placement
    tw.place_ball(env_ids, pos, vel=None, ang_vel=None)
    tw.robots, tw.team                              # the robot names (A1.., B1..) and their teams (0 = A, 1 = B)

The world (soccer_twin_model.compose): the match world's model (soccer_scene.build_spec: the turf and its contact, the
goals with posts, crossbars and soft nets, the ball with its own contact and thin-shell inertia, the foot-ball contact
pairs, each robot's contact bits) with the robots this twin fields; the ball's rolling resistance on the turf as the
match applies it every physics step (soccer.World._rolling_resistance). Every robot (team A attacks +x, team B -x;
world frame) takes one row of joint targets per 20 ms control step through the match's chain (the robot's chain JSON,
once per robot): the row limiter, the 20 ms action latency, the platform's PD every 5 ms, the vendor's torque-speed
curves and torque limits. The rows of team B's robots are the caller's, as are team A's.

state(): torch tensors, num_envs first, robots second (the order of tw.robots):
  joint_pos, joint_vel, row (num_envs, R, n_joints); trunk_pos, trunk_quat (wxyz), trunk_vel (world), trunk_ang_vel
  (trunk frame), gyro, accelerometer (R, 3), trunk_height (the imu site), foot_pos (R, 2, 3: the soles' centres, left,
  right), fallen (the match's fall rule), held (R); ball_pos, ball_vel (world), ball_ang_vel (world) (num_envs, 3);
  ball_in_goal (+1: in team B's goal = a goal for A, -1: a goal for B, 0), ball_out (the whole ball off the field, not
  a goal), last_touch (robot index, -1: none since the last placement); step.
events (st["events"], this control step or, with n > 1, these n control steps):
  goal (+1 / -1 / 0: the ball entered a goal), ball_out (the ball left the field), touch (R: a robot's touch of the ball,
  the match's rule: a contact after 10 control steps without one), ball_contact (R: any contact), ball_impulse (R: the
  normal impulse of the robot's contacts on the ball, N s), robot_impulse (R, R: the normal impulse between two robots,
  N s), goal_contact (R: touching a post, crossbar or net), ball_post (the ball touched a post or crossbar), fell (R:
  fallen this step), off_carpet (R: the trunk beyond the border strip, the match's rule).
These follow the match's referee (soccer.World._referee, _ball_out, _fall_step, off_carpet); the twin has no referee
of its own: nothing restarts, nothing is penalized, nobody scores; the caller resets what it wants.

Not in the twin: the referee and the game states, the clock, the cameras and images, the other robots' skill layer (an
Athlete robot). float32 MuJoCo Warp instead of float64 MuJoCo C: see the parity numbers in /opt/robot/toolkit.toml.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))):   # the seat; a repository checkout
    if os.path.isdir(os.path.join(_p, "bodies", "gpu")) and _p not in sys.path:
        sys.path.insert(0, _p)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from bodies.gpu import twin as T  # noqa: E402  (torch, torch._dynamo, then warp / mujoco_warp)

import json  # noqa: E402
import math  # noqa: E402

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

import soccer_twin_model as STM  # noqa: E402

RULES = STM.RULES
CONTROL_DT = RULES["control_dt"]


def _quat_rotate(q, v):
    """Rotate vectors v (..., 3) by unit quaternions q (..., 4, wxyz)."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


class SoccerTwin(T.GpuTwin):
    """num_envs soccer worlds (module docstring). body: booster_t1_23dof or booster_t2 (every robot, as in the
    match); team_a, team_b: the robots per team, by default the match's 3 v 3 (team_a 1-3, team_b 0-3 can be set);
    nconmax / njmax: MuJoCo Warp's contact and constraint buffers per world (defaults sized for the robots fielded);
    seed: the kick-off jitter's generator."""

    def __init__(self, body: str = "booster_t1_23dof", team_a: int = STM.MAX_PER_TEAM,
                 team_b: int = STM.MAX_PER_TEAM, num_envs: int = 1024,
                 device: str = "cuda:0", nconmax: int | None = None, njmax: int | None = None, seed: int = 0,
                 graph: bool = True):
        self.body = body
        self.robots = STM.robot_names(team_a, team_b)
        R = self.n_robots = len(self.robots)
        chain, one = STM.chain_of(body, self.robots)
        self.nj = one.n
        self.joints = list(one.joints)
        m = mujoco.MjModel.from_xml_string(STM.compose(body, team_a, team_b))
        if nconmax is None:
            nconmax = 48 + 40 * R
        if njmax is None:
            njmax = 3 * nconmax + 16 * R
        super().__init__(m, chain, num_envs=num_envs, device=device, prefix="", nconmax=nconmax, njmax=njmax,
                         seed=seed, graph=graph)
        dev, L, N = self.dev, torch.long, self.n_envs
        self._gen = torch.Generator(device=dev)
        self._gen.manual_seed(int(seed))
        self.team = torch.tensor([0 if r[0] == "A" else 1 for r in self.robots], device=dev, dtype=L)
        # indices
        rq, rv = [], []
        for r in self.robots:
            j = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                     and m.body(int(m.jnt_bodyid[j])).name == r + ":trunk")
            rq.append(int(m.jnt_qposadr[j]) + torch.arange(7))
            rv.append(int(m.jnt_dofadr[j]) + torch.arange(6))
        self.r_q7 = torch.stack(rq).to(dev)                     # (R, 7)
        self.r_v6 = torch.stack(rv).to(dev)                     # (R, 6)
        self.r_jq = self.jq.view(R, self.nj)
        self.r_jv = self.jv.view(R, self.nj)
        bj = m.joint("ball")
        self.b_q7 = int(m.jnt_qposadr[bj.id]) + torch.arange(7, device=dev)
        self.b_v6 = int(m.jnt_dofadr[bj.id]) + torch.arange(6, device=dev)
        self.ball_geom = m.geom("ball").id
        self.ball_body = int(m.geom_bodyid[self.ball_geom])
        sid = lambda n: m.site(n).id  # noqa: E731
        self.imu = torch.tensor([sid(r + ":imu") for r in self.robots], device=dev, dtype=L)
        self.feet = torch.tensor([[sid(r + ":left_foot"), sid(r + ":right_foot")] for r in self.robots], device=dev,
                                 dtype=L)

        def sens(name):
            return torch.stack([int(m.sensor_adr[m.sensor(f"{r}:{name}").id]) + torch.arange(3)
                                for r in self.robots]).to(dev)
        self.s_gyro, self.s_acc = sens("torso_gyro"), sens("accelerometer")
        g_robot = torch.full((m.ngeom,), -1, dtype=L)
        g_goal = torch.zeros(m.ngeom, dtype=torch.bool)
        g_post = torch.zeros(m.ngeom, dtype=torch.bool)
        for g in range(m.ngeom):
            name = m.geom(g).name or ""
            bname = m.body(int(m.geom_bodyid[g])).name
            if ":" in bname and bname.split(":")[0] in self.robots and (m.geom_contype[g] or m.geom_conaffinity[g]):
                g_robot[g] = self.robots.index(bname.split(":")[0])
            if name.startswith(("post_", "bar_", "netc_")):
                g_goal[g] = True
                g_post[g] = not name.startswith("netc_")
        self.g_robot, self.g_goal, self.g_post = g_robot.to(dev), g_goal.to(dev), g_post.to(dev)
        # the ball's rolling resistance (soccer.World: its force from the model's mass and inertia)
        bm = float(m.body_mass[self.ball_body])
        B = RULES["ball"]
        self.rr_force = bm * B["roll_decel"] * (1.0 + float(m.body_inertia[self.ball_body][0]) / (bm * STM.BALL_R ** 2))
        self.rr_air_z, self.rr_ramp = B["roll_air_z"], B["roll_ramp_speed"]
        # the fall rule, the referee's hold
        br = RULES["bodies"][body]
        self.fall_z, self.fall_tilt = br["fall_z"], RULES["robots"]["fall_tilt_deg"]
        self.place_hold_s = RULES["robots"]["place_hold_s"]
        self.touch_gap = RULES["robots"]["touch_gap_steps"]
        # Warp views
        t = lambda a: wp.to_torch(a)  # noqa: E731
        d = self.wd
        self.xfrc, self.cvel, self.xipos = t(d.xfrc_applied), t(d.cvel), t(d.xipos)
        self.geom_xpos = t(d.geom_xpos)
        self.c_geom, self.c_world = t(d.contact.geom), t(d.contact.worldid)
        self.c_efc = t(d.contact.efc_address)
        self.efc_force = t(d.efc.force)
        self.nacon = t(d.nacon)
        self.naconmax = int(self.c_geom.shape[0])
        self._cidx = torch.arange(self.naconmax, device=dev)
        # per robot: the referee's hold, contacts and touches
        f32 = torch.float32
        self.r_held_until = torch.zeros(N, R, dtype=L, device=dev)
        self.r_held_pose = torch.zeros(N, R, 7, dtype=self.qpos.dtype, device=dev)
        self.last_contact_k = torch.full((N, R), -10 ** 6, dtype=L, device=dev)
        self.last_touch = torch.full((N,), -1, dtype=L, device=dev)
        # the accumulators: flat, each followed by one spare slot per contact buffer entry (a contact that does not
        # count adds 0 to its own spare slot: no atomic contention on one address)
        C = self.naconmax
        self._buf = {k: torch.zeros(n + C, dtype=f32, device=dev) for k, n in
                     (("ball_contact", N * R), ("ball_impulse", N * R), ("robot_impulse", N * R * R),
                      ("robot_impulse_t", N * R * R), ("goal_contact", N * R), ("ball_post", N))}
        self._acc = dict(ball_contact=self._buf["ball_contact"][:N * R].view(N, R),
                         ball_impulse=self._buf["ball_impulse"][:N * R].view(N, R),
                         robot_impulse=self._buf["robot_impulse"][:N * R * R].view(N, R * R),
                         robot_impulse_t=self._buf["robot_impulse_t"][:N * R * R].view(N, R * R),
                         goal_contact=self._buf["goal_contact"][:N * R].view(N, R),
                         ball_post=self._buf["ball_post"][:N])
        self._prev_fallen = torch.zeros(N, R, dtype=torch.bool, device=dev)
        self._prev_goal = torch.zeros(N, dtype=torch.long, device=dev)
        self._prev_out = torch.zeros(N, dtype=torch.bool, device=dev)
        self.events = {}
        self._ready = True
        self.reset()

    # ------------------------------------------------------------------ the physics step (the match's tick)
    def _phys(self):
        b = self.ball_body
        v = self.cvel[:, b, 3:5]
        sp = torch.linalg.norm(v, dim=-1, keepdim=True)
        on = (self.xipos[:, b, 2:3] <= self.rr_air_z) & (sp > 1e-6)
        f = -self.rr_force * torch.clamp(sp / self.rr_ramp, max=1.0) * v / sp.clamp(min=1e-6)
        self.xfrc[:, b, :] = 0.0
        self.xfrc[:, b, :2] = torch.where(on, f, torch.zeros_like(f)).to(self.xfrc.dtype)
        super()._phys()
        held = (self.k[:, None] < self.r_held_until)[..., None]          # (N, R, 1)
        q = self.qpos[:, self.r_q7]
        self.qpos[:, self.r_q7] = torch.where(held, self.r_held_pose, q)
        qv = self.qvel[:, self.r_v6]
        self.qvel[:, self.r_v6] = torch.where(held, torch.zeros_like(qv), qv)
        self._contacts()

    def _contacts(self):
        """This physics step's contacts into the control step's accumulators (no host sync)."""
        R, N, dt = self.n_robots, self.n_envs, self.c.physics_dt
        ok = self._cidx < self.nacon[0]
        g = self.c_geom.long().clamp(min=0)
        g1, g2 = g[:, 0], g[:, 1]
        w = self.c_world.long().clamp(0, N - 1)
        r1, r2 = self.g_robot[g1], self.g_robot[g2]
        adr = self.c_efc[:, 0].long()
        fn = self.efc_force[w, adr.clamp(min=0)].float() * ((adr >= 0) & ok)
        B, ci = self._buf, self._cidx
        isb1, isb2 = g1 == self.ball_geom, g2 == self.ball_geom
        rb = torch.where(isb1, r2, torch.where(isb2, r1, torch.full_like(r1, -1)))
        m = ok & (rb >= 0)
        idx = torch.where(m, w * R + rb.clamp(min=0), N * R + ci)
        B["ball_contact"].index_put_((idx,), m.float(), accumulate=True)
        B["ball_impulse"].index_put_((idx,), fn * dt * m, accumulate=True)
        m = ok & (r1 >= 0) & (r2 >= 0) & (r1 != r2)
        i12 = torch.where(m, w * R * R + r1.clamp(min=0) * R + r2.clamp(min=0), N * R * R + ci)
        i21 = torch.where(m, w * R * R + r2.clamp(min=0) * R + r1.clamp(min=0), N * R * R + ci)
        B["robot_impulse"].index_put_((i12,), fn * dt * m, accumulate=True)
        B["robot_impulse_t"].index_put_((i21,), fn * dt * m, accumulate=True)
        rg = torch.where(self.g_goal[g1], r2, torch.where(self.g_goal[g2], r1, torch.full_like(r1, -1)))
        m = ok & (rg >= 0)
        idx = torch.where(m, w * R + rg.clamp(min=0), N * R + ci)
        B["goal_contact"].index_put_((idx,), m.float(), accumulate=True)
        m = ok & ((isb1 & self.g_post[g2]) | (isb2 & self.g_post[g1]))
        B["ball_post"].index_put_((torch.where(m, w, N + ci),), m.float(), accumulate=True)

    # ------------------------------------------------------------------ control steps
    def _rows(self, rows):
        r = torch.as_tensor(rows, dtype=torch.float32, device=self.dev)
        if r.dim() >= 2 and r.shape[-2:] == (self.n_robots, self.nj):
            r = r.reshape(*r.shape[:-2], self.n_robots * self.nj)
        return r

    def step(self, rows, n: int = 1) -> dict:
        """n control steps with the same rows (num_envs, R, n_joints) (or (num_envs, R * n_joints)) for every robot of
        both teams; returns the state with this step's events (st["events"]; n > 1: over the n steps)."""
        rows = self._rows(rows)
        ev = None
        for _ in range(int(n)):
            for a in self._buf.values():
                a.zero_()
            self._quiet = True
            try:
                T.GpuTwin.step(self, rows, n=1)
            finally:
                self._quiet = False
            e = self._events()
            ev = e if ev is None else self._merge(ev, e)
        self.events = ev
        return self.state()

    @staticmethod
    def _merge(a, b):
        out = {}
        for k, v in a.items():
            if k == "goal":
                out[k] = torch.where(v != 0, v, b[k])
            elif v.dtype == torch.bool:
                out[k] = v | b[k]
            else:
                out[k] = v + b[k]
        return out

    def _events(self) -> dict:
        """The referee's view of the control step that just ended (soccer.World._referee's order: contacts, touches,
        goals, out of play), from the same fields the match reads."""
        R, N = self.n_robots, self.n_envs
        A = self._acc
        k = self.k - 1                                            # the step that just ended (the match's k)
        bp = self.geom_xpos[:, self.ball_geom].float()            # soccer.World.ball_pos (d.geom_xpos)
        contact = A["ball_contact"] > 0
        start = contact & ((k[:, None] - self.last_contact_k) > self.touch_gap)
        rxy = self.qpos[:, self.r_q7[:, :2]].float()             # (N, R, 2)
        dist = torch.linalg.norm(rxy - bp[:, None, :2], dim=-1)
        dist = torch.where(start, dist, torch.full_like(dist, float("inf")))
        near = dist.argmin(-1)
        self.last_touch = torch.where(start.any(-1), near, self.last_touch)
        self.last_contact_k = torch.where(contact, k[:, None], self.last_contact_k)
        goal = self.ball_in_goal(bp)
        out = self.ball_out(bp) & (goal == 0)
        fallen = self.fallen()
        ev = dict(goal=torch.where(self._prev_goal == 0, goal, torch.zeros_like(goal)),
                  ball_out=out & ~self._prev_out, touch=start, ball_contact=contact,
                  ball_impulse=A["ball_impulse"].clone(),
                  robot_impulse=(A["robot_impulse"] + A["robot_impulse_t"]).view(N, R, R),
                  goal_contact=A["goal_contact"] > 0, ball_post=A["ball_post"] > 0, fell=fallen & ~self._prev_fallen,
                  off_carpet=self.off_carpet())
        self._prev_goal, self._prev_out, self._prev_fallen = goal, out, fallen
        return ev

    # ------------------------------------------------------------------ the rules' geometry (the match's)
    @staticmethod
    def ball_in_goal(bp):
        """+1 where the ball is in team B's goal (a goal for team A, at +x), -1 in team A's, else 0 (bp (N, 3))."""
        inside = (bp[:, 0].abs() > STM.HALF_L + STM.BALL_R) & (bp[:, 1].abs() < STM.GOAL_W / 2) & \
            (bp[:, 2] < STM.GOAL_H)
        return torch.where(inside, torch.sign(bp[:, 0]).long(), torch.zeros_like(bp[:, 0], dtype=torch.long))

    @staticmethod
    def ball_out(bp):
        """The whole ball beyond a touch line or a goal line (a goal included: ball_in_goal tells)."""
        return (bp[:, 1].abs() > STM.HALF_W + STM.BALL_R) | (bp[:, 0].abs() > STM.HALF_L + STM.BALL_R)

    def fallen(self):
        """(N, R): the match's fall rule (the imu site below fall_z or the trunk tilted beyond fall_tilt_deg)."""
        z = self.site_xpos[:, self.imu, 2].float()
        q = self.qpos[:, self.r_q7[:, 3:]].float()
        up = 1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2)
        tilt = torch.rad2deg(torch.arccos(torch.clamp(up, -1.0, 1.0)))
        return (z < self.fall_z) | (tilt > self.fall_tilt)

    def off_carpet(self):
        """(N, R): the trunk off the area robots may stand on (soccer.off_carpet: beyond the border strip; in a goal
        only beyond its back + 0.3 m)."""
        xy = self.qpos[:, self.r_q7[:, :2]].float()
        mg, ge = RULES["robots"]["off_carpet_margin"], RULES["robots"]["off_carpet_goal_extra"]
        in_goal = (xy[..., 0].abs() > STM.HALF_L) & (xy[..., 1].abs() < STM.GOAL_W / 2 + 0.05)
        beyond = (xy[..., 0].abs() > STM.PLAY_X + mg) | (xy[..., 1].abs() > STM.PLAY_Y + mg)
        return torch.where(in_goal, xy[..., 0].abs() > STM.HALF_L + STM.GOAL_D + ge, beyond)

    # ------------------------------------------------------------------ placement
    def _ids(self, env_ids):
        if env_ids is None:
            return torch.arange(self.n_envs, device=self.dev)
        return torch.as_tensor(env_ids, device=self.dev).long().reshape(-1)

    def _ridx(self, robots):
        if robots is None:
            return list(range(self.n_robots))
        return [self.robots.index(r) if isinstance(r, str) else int(r) for r in robots]

    def _place_robots(self, ids, ridx, x, y, yaw, q=None, hold_s=None):
        dev, k, nr = self.dev, len(ids), len(ridx)
        hold_s = self.place_hold_s if hold_s is None else float(hold_s)
        f = lambda v: torch.as_tensor(v, dtype=torch.float32, device=dev).expand(k, nr)  # noqa: E731
        pose = torch.cat([torch.stack([f(x), f(y), torch.full((k, nr), float(self.base_z), device=dev)], -1),
                          T.yaw_quat(f(yaw))], -1).to(self.qpos.dtype)       # (k, nr, 7)
        rest = self.rest.view(self.n_robots, self.nj)[ridx]
        qj = rest.expand(k, nr, self.nj) if q is None else \
            torch.as_tensor(q, dtype=torch.float32, device=dev).expand(k, nr, self.nj)
        ri = torch.as_tensor(ridx, device=dev)
        I = ids[:, None]
        self.qpos[I, self.r_q7[ri].reshape(1, -1)] = pose.reshape(k, -1)
        self.qvel[I, self.r_v6[ri].reshape(1, -1)] = 0.0
        self.qpos[I, self.r_jq[ri].reshape(1, -1)] = qj.reshape(k, -1).to(self.qpos.dtype)
        self.qvel[I, self.r_jv[ri].reshape(1, -1)] = 0.0
        cols = (ri[:, None] * self.nj + torch.arange(self.nj, device=dev)).reshape(-1)
        C = cols[None, :]
        self.row[I, C] = qj.reshape(k, -1)
        self.qd_row[I, C] = 0.0
        self.ff_row[I, C] = 0.0
        self.kp_row[I, C] = self.kp0[cols]
        self.kd_row[I, C] = self.kd0[cols]
        pack = self._pack()[ids][:, cols]                                   # (k, ncols, 5)
        for j in range(self.ring.shape[0]):
            self.ring[j, I, C] = pack
        self.tau[I, C] = 0.0
        self.meas_q[I, C] = qj.reshape(k, -1)
        self.meas_qd[I, C] = 0.0
        self.qacc_warmstart[ids] = 0.0
        self.r_held_until[I, ri[None, :]] = (self.k[ids] + int(round(hold_s / CONTROL_DT)))[:, None]
        self.r_held_pose[I, ri[None, :]] = pose
        self._prev_fallen[I, ri[None, :]] = False

    def _place_ball(self, ids, pos, vel=None, ang_vel=None):
        k, dev = len(ids), self.dev
        p = torch.as_tensor(pos, dtype=torch.float32, device=dev)
        if p.shape[-1] == 2:
            p = torch.cat([p, torch.full((*p.shape[:-1], 1), STM.BALL_R, device=dev)], -1)
        p = p.expand(k, 3)
        qb = torch.cat([p, torch.tensor([1.0, 0, 0, 0], device=dev).expand(k, 4)], -1)
        v = torch.zeros(k, 6, device=dev)
        if vel is not None:
            v[:, :3] = torch.as_tensor(vel, dtype=torch.float32, device=dev).expand(k, 3)
        if ang_vel is not None:                    # world frame in; the free joint's angular velocity is the ball's
            v[:, 3:] = torch.as_tensor(ang_vel, dtype=torch.float32, device=dev).expand(k, 3)   # (identity quat)
        I = ids[:, None]
        self.qpos[I, self.b_q7[None, :]] = qb.to(self.qpos.dtype)
        self.qvel[I, self.b_v6[None, :]] = v.to(self.qvel.dtype)
        self.qacc_warmstart[ids] = 0.0
        self.last_touch[ids] = -1
        self.last_contact_k[ids] = -10 ** 6
        self._prev_goal[ids] = 0
        self._prev_out[ids] = False

    def _forward(self):
        with wp.ScopedDevice(self.wp_device):
            mjw.forward(self.wm, self.wd)

    def place_robots(self, env_ids, robots, x, y, yaw, q=None, hold_s: float | None = None) -> dict:
        """Put robots (names or indices) of worlds env_ids upright at (x, y, yaw) (world frame; scalars or (k, len(
        robots)) tensors) at the rest pose (or joints q) and the stand height, at rest; their trunks held hold_s
        (default the match's 1 s after a referee's placement). Returns the state."""
        with self._in():
            self._place_robots(self._ids(env_ids), self._ridx(robots), x, y, yaw, q, hold_s)
            self._forward()
        self._out()
        return self.state()

    def place_ball(self, env_ids, pos, vel=None, ang_vel=None) -> dict:
        """Put the ball of worlds env_ids at pos ((k, 3) or (k, 2): on the turf) with velocity vel and angular
        velocity ang_vel (world frame; default at rest). Clears the last touch. Returns the state."""
        with self._in():
            self._place_ball(self._ids(env_ids), pos, vel, ang_vel)
            self._forward()
        self._out()
        return self.state()

    def reset(self, env_ids=None, kickoff: str = "A", jitter: bool = False, **kw) -> dict:
        """Worlds env_ids (default all) at the match's kick-off: the ball on the centre mark, robot j of each team at
        spot j of its formation (soccer.World.KICKOFF_SPOTS; team `kickoff` kicking), held 1 s; jitter: the referee's
        seeded jitter (the kicker 5 cm, the goalkeeper 10 cm along the line, the others 30 cm)."""
        if not getattr(self, "_ready", False):
            return T.GpuTwin.reset(self, env_ids=env_ids, **kw)
        ids = self._ids(env_ids)
        k = len(ids)
        J = RULES["kickoff"]["jitter"]
        gk = RULES["kickoff"]["goalkeeper"]
        kicker = RULES["kickoff"]["kicker"]
        with self._in():
            xs, ys, yaws = [], [], []
            for i, r in enumerate(self.robots):
                t, j = r[0], int(r[1:]) - 1
                kicking = t == kickoff
                x, y, yaw = STM.kickoff_spots(t, kicking)[j]
                if jitter:
                    s = J["kicker"] if (kicking and j == kicker) else J["other"]
                    u = (torch.rand(k, 2, generator=self._gen, device=self.dev) * 2 - 1)
                    if gk and j == gk - 1 and not (kicking and j == kicker):
                        dxy = torch.stack([torch.zeros(k, device=self.dev), u[:, 1] * J["keeper_y"]], -1)
                    else:
                        dxy = u * s
                    sg = 1.0 if t == "A" else -1.0
                    x, y = x + sg * dxy[:, 0], y + sg * dxy[:, 1]
                xs.append(torch.as_tensor(x, dtype=torch.float32, device=self.dev).expand(k))
                ys.append(torch.as_tensor(y, dtype=torch.float32, device=self.dev).expand(k))
                yaws.append(torch.full((k,), yaw, device=self.dev))
            self._place_robots(ids, list(range(self.n_robots)), torch.stack(xs, -1), torch.stack(ys, -1),
                               torch.stack(yaws, -1))
            self._place_ball(ids, (0.0, 0.0, STM.BALL_R))
            self._forward()
        self._out()
        return self.state()

    # ------------------------------------------------------------------ reading the worlds
    def state(self) -> dict:
        if getattr(self, "_quiet", False) or not getattr(self, "_ready", False):
            return {}
        R, nj = self.n_robots, self.nj
        N = self.n_envs
        f = lambda x: x.float()  # noqa: E731
        q7 = f(self.qpos[:, self.r_q7])
        v6 = f(self.qvel[:, self.r_v6])
        bq, bv = f(self.qpos[:, self.b_q7]), f(self.qvel[:, self.b_v6])
        bp = self.geom_xpos[:, self.ball_geom].float()
        return dict(
            robots=self.robots, team=self.team,
            joint_pos=f(self.qpos[:, self.r_jq]), joint_vel=f(self.qvel[:, self.r_jv]), row=self.row.view(N, R, nj),
            trunk_pos=q7[..., :3], trunk_quat=q7[..., 3:], trunk_vel=v6[..., :3], trunk_ang_vel=v6[..., 3:],
            gyro=f(self.sensordata[:, self.s_gyro]), accelerometer=f(self.sensordata[:, self.s_acc]),
            trunk_height=f(self.site_xpos[:, self.imu, 2]), foot_pos=f(self.site_xpos[:, self.feet]),
            fallen=self.fallen(), held=self.k[:, None] < self.r_held_until,
            ball_pos=bq[:, :3], ball_vel=bv[:, :3], ball_ang_vel=_quat_rotate(bq[:, 3:], bv[:, 3:]),
            ball_in_goal=self.ball_in_goal(bp), ball_out=self.ball_out(bp) & (self.ball_in_goal(bp) == 0),
            last_touch=self.last_touch, step=self.k, events=self.events)

    def info(self) -> dict:
        out = super().info()
        out.update(robots=self.robots, body=self.body, nconmax=int(self.naconmax // self.n_envs),
                   njmax=int(self.wd.njmax))
        return out

    def overflow(self) -> dict:
        """MuJoCo Warp's buffers in use now: contacts (all worlds) against their capacity, the most constraints of a
        world against njmax (raise nconmax / njmax when either is full: contacts beyond them are dropped)."""
        return {"contacts": int(self.nacon[0]), "naconmax": self.naconmax,
                "nefc_max": int(wp.to_torch(self.wd.nefc).max()), "njmax": int(self.wd.njmax)}


def throughput(tw: SoccerTwin, seconds: float = 5.0, rows=None) -> dict:
    """Worlds' control steps per second (env steps / s) holding rows (default: the rows in force)."""
    import time
    r = tw.row.clone() if rows is None else rows
    tw.step(r)
    torch.cuda.synchronize(tw.dev) if tw.dev.type == "cuda" else None
    n, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        tw.step(r, n=10)
        n += 10
    torch.cuda.synchronize(tw.dev) if tw.dev.type == "cuda" else None
    dt = time.time() - t0
    return {"num_envs": tw.n_envs, "robots": len(tw.robots), "env_steps_per_s": n * tw.n_envs / dt,
            "robot_steps_per_s": n * tw.n_envs * len(tw.robots) / dt, "seconds": round(dt, 2),
            "sim_seconds_per_s": n * CONTROL_DT * tw.n_envs / dt}


def bench(configs=((3, 3), (1, 1), (1, 0)), envs=(1024, 4096, 8192), body="booster_t1_23dof", seconds=8.0,
          warm_s=2.0, device="cuda:0") -> list:
    """Throughput of the twin on this GPU: every robot on rows near its rest pose (0.1 rad of noise per world; no
    balance: after the referee's 1 s hold most robots fall and lie), the ball rolling at 2 m/s from the centre mark;
    timed after warm_s simulated seconds. GPU memory: what the twin took from the free memory."""
    out = []
    for a, b in configs:
        for n in envs:
            torch.cuda.empty_cache()
            free0 = torch.cuda.mem_get_info(device)[0]
            try:
                tw = SoccerTwin(body, a, b, num_envs=n, device=device)
                st = tw.reset()
                tw.place_ball(None, torch.tensor([0.0, 0.0, STM.BALL_R]), vel=torch.tensor([2.0, 0.5, 0.0]))
                g = torch.Generator(device=tw.dev).manual_seed(0)
                rows = st["joint_pos"] + 0.1 * torch.randn(st["joint_pos"].shape, generator=g, device=tw.dev)
                tw.step(rows, n=int(round(warm_s / CONTROL_DT)))
                torch.cuda.synchronize(tw.dev)
                used = (free0 - torch.cuda.mem_get_info(device)[0]) / 2 ** 30
                r = throughput(tw, seconds=seconds, rows=rows)
            except Exception as e:  # noqa: BLE001  (out of memory: the largest that fits is reported)
                out.append({"team_a": a, "team_b": b, "num_envs": n, "error": f"{type(e).__name__}: {e}"[:200]})
                print(json.dumps(out[-1]), flush=True)
                tw = st = rows = None
                torch.cuda.empty_cache()
                continue
            r.update(team_a=a, team_b=b, body=body, gpu=torch.cuda.get_device_name(tw.dev), gpu_mem_gb=round(used, 2),
                     fallen_frac=round(float(tw.state()["fallen"].float().mean()), 3), buffers=tw.overflow())
            out.append(r)
            print(json.dumps(r), flush=True)
            del tw, st, rows
    return out


__all__ = ["SoccerTwin", "throughput", "bench", "RULES", "STM", "math"]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="the soccer twin's throughput on this GPU")
    ap.add_argument("--body", default="booster_t1_23dof")
    ap.add_argument("--configs", default="3v3,1v1,1v0")
    ap.add_argument("--envs", default="1024,4096,8192")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--warm", type=float, default=2.0, help="simulated seconds before timing")
    a = ap.parse_args()
    cf = [tuple(int(x) for x in c.split("v")) for c in a.configs.split(",")]
    bench(cf, [int(x) for x in a.envs.split(",")], a.body, a.seconds, a.warm)
