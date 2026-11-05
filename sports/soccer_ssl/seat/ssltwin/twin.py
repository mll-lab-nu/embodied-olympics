"""SSLTwin: TwinWorld (the batched physics) with the match's start positions, restarts, SSL-Vision and readable state.

    tw = SSLTwin(num_envs=4096, device="cuda", seed=0)   # the match's 11 v 11 (n_blue=, n_yellow= set the team sizes)
    tw.reset()                                    # every world at the kick-off formation, blue kicking off
    ev = tw.step(cmd, n=5)                        # cmd: RobotControl fields per robot, n control steps of 10 ms
    st = tw.state()                               # the true state (tensors, num_envs first)
    sv = tw.seen()                                # SSL-Vision's tracker output, as a seat receives it

Robots: R = n_blue + n_yellow, blue first (index i < n_blue), in the world frame (blue attacks +x). The default is the
match's: 11 v 11 (Division A's team size); robots per team can be set (0 to 11 each, at least one robot). Both teams are the
caller's: each step() takes a command for every robot; a robot that is sent nothing keeps its last command until the
firmware's timeout lapses it (then it brakes to rest and stands).

Commands (step): a dict of (num_envs, R) tensors in the units of the SSL simulation protocol's RobotControl, the
Engineer track's act: forward, left (m/s, the robot's own frame), angular (rad/s), kick_speed (m/s; > 0 arms the
kicker), kick_angle (deg; > 0: the chip), dribbler_speed (rpm), send (bool: the robot gets this command; default
every robot). Missing fields are 0. The command is sent at the first of the n control steps, as one RobotControl.

Events (step's return, over its n control steps): goal (+1 blue scored, -1 yellow scored, 0), out (the ball left the
field), score (num_envs, 2), t (s since the reset). With restarts=True (the match's referee): after a goal the
conceding team kicks off from the kick-off formation, after an out the ball goes to the game controller's restart
position; with restarts=False nothing is moved. The clock never ends a game: resets are the caller's.

Placement: reset(env_ids, kickoff) and place(env_ids, pose, ball, ball_vel) put robots and the ball anywhere.
Frames: mirror(xy) / mirror_pose(pose) turn world coordinates into the other team's frame (x, y -> -x, -y; yaw + pi).
"""
from __future__ import annotations

import math

import torch

from .vision import BatchedVision
from .world import TEAM_BLUE, TEAM_YELLOW, TwinWorld

FIELDS = ("forward", "left", "angular", "kick_speed", "kick_angle", "dribbler_speed")


class SSLTwin:
    def __init__(self, num_envs=1024, n_blue=None, n_yellow=None, vision=True, max_n=10, device="cpu", seed=0,
                 graph=None, dtype=torch.float32, **world_kw):
        """n_blue, n_yellow: the robots per team, by default the match's (the division's team size); vision: run the batched SSL-Vision model and tracker (seen()); max_n: the most control steps one step()
        call runs (the vision ring's size); graph: replay CUDA graphs on a CUDA device (default: on CUDA)."""
        self.w = TwinWorld(num_envs, n_blue, n_yellow, device=device, dtype=dtype, seed=seed, **world_kw)
        w = self.w
        self.B, self.nb, self.ny, self.R = w.B, w.nb, w.ny, w.R
        self.device, self.dtype = w.device, w.dtype
        self.max_n = int(max_n)
        self.vision = BatchedVision(w, self.max_n) if vision else None
        self.graph = (w.device.type == "cuda") if graph is None else bool(graph)
        self._graph_n = None
        self.all = torch.arange(self.B, device=w.device)
        self._spots = _kickoff_spots()

    # ------------------------------------------------------------------------------------------- placement
    def kickoff_formation(self, n, kickoff=TEAM_BLUE):
        """(pose (n, R, 3), ball (n, 2)): the official kick-off formation, team `kickoff` kicking, the ball on the
        centre spot (world frame)."""
        pose = torch.zeros(n, self.R, 3, device=self.device, dtype=self.dtype)
        for i in range(self.R):
            team = TEAM_BLUE if i < self.nb else TEAM_YELLOW
            k = i if team == TEAM_BLUE else i - self.nb
            spots = self._spots[0 if team == kickoff else 1]
            x, y = spots[k % len(spots)]
            sgn = 1.0 if team == TEAM_BLUE else -1.0
            pose[:, i, 0], pose[:, i, 1] = sgn * x, sgn * y
            pose[:, i, 2] = 0.0 if team == TEAM_BLUE else math.pi
        return pose, torch.zeros(n, 2, device=self.device, dtype=self.dtype)

    def _ids(self, env_ids):
        if env_ids is None:
            return self.all
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long).flatten()

    def reset(self, env_ids=None, kickoff=TEAM_BLUE):
        """worlds env_ids (default all) at the kick-off formation; score, clock and counters zero; the tracker
        forgets them. Returns state()."""
        e = self._ids(env_ids)
        if e.numel():
            pose, ball = self.kickoff_formation(e.numel(), kickoff)
            self.w.set_robots(e, pose)
            self.w.set_ball(e, ball)
            self.w.reset_counters(e)
            if self.vision is not None:
                self.vision.reset(e)
        return self.state()

    def place(self, env_ids, pose=None, ball=None, ball_vel=None, robot_vel=None):
        """put robots (pose (n, R, 3) world x, y, yaw; robot_vel (n, R, 3) world vx, vy, w, default at rest) and / or
        the ball (ball (n, 2 or 3), ball_vel (n, 2 or 3)) in worlds env_ids; score and clock are kept."""
        e = self._ids(env_ids)
        if pose is not None:
            self.w.set_robots(e, pose, robot_vel)
        if ball is not None:
            self.w.set_ball(e, ball, ball_vel)
        return self.state()

    # ------------------------------------------------------------------------------------------- stepping
    def _command(self, cmd):
        B, R = self.B, self.R
        out = {}
        for f in FIELDS:
            v = cmd.get(f)
            out[f] = torch.zeros(B, R, device=self.device, dtype=self.dtype) if v is None else \
                torch.as_tensor(v, device=self.device, dtype=self.dtype).expand(B, R)
        s = cmd.get("send")
        out["send"] = torch.ones(B, R, dtype=torch.bool, device=self.device) if s is None else \
            torch.as_tensor(s, device=self.device, dtype=torch.bool).expand(B, R)
        unknown = set(cmd) - set(FIELDS) - {"send"}
        if unknown:
            raise ValueError(f"unknown command fields {sorted(unknown)}; RobotControl's are {FIELDS} and send")
        return out

    def step(self, cmd=None, n=1, restarts=True):
        """n control steps (10 ms each) of every world; cmd (dict of (B, R) tensors, see the module docstring) is sent
        at the first one; cmd None sends nothing (every robot keeps its command until it lapses). Returns the
        events."""
        n = int(n)
        if not 1 <= n <= self.max_n:
            raise ValueError(f"n = {n}: 1 to max_n = {self.max_n} control steps per call")
        w = self.w
        c = self._command(cmd or {"send": torch.zeros(self.B, self.R, dtype=torch.bool, device=self.device)})
        if self.graph and self._graph_n in (None, n):
            if self._graph_n is None:
                w.capture(n, with_command=True)
                self._graph_n = n
            f = w.replay(**c)
            goal, out = f["goal"].clone(), f["out"].clone()
            if self.vision is not None:
                for i in range(n):
                    self.vision.record(w.hist_ball[i], w.hist_rob[i], w.hist_k[i])
        else:
            goal = torch.zeros(self.B, device=self.device, dtype=torch.long)
            out = torch.zeros(self.B, device=self.device, dtype=torch.bool)
            w.command(**c)
            for _ in range(n):
                fl = w.step()
                goal = torch.where(goal == 0, fl["goal"], goal)
                out = out | fl["out"]
                if self.vision is not None:
                    self.vision.record(w.bp, torch.cat([w.rp, w.ryaw.unsqueeze(-1)], -1), w.k)
        if self.vision is not None:
            self.vision.update()
        if restarts:
            self._restarts(goal, out)
        return dict(goal=goal, out=out & (goal == 0), score=w.score.clone(), t=w.t.clone())

    def _restarts(self, goal, out):
        w = self.w
        for scorer, kicker in ((1, TEAM_YELLOW), (-1, TEAM_BLUE)):   # the conceding team kicks off
            g = (goal == scorer).nonzero().flatten()
            if g.numel():
                keep, t = w.score[g].clone(), w.t[g].clone()
                pose, ball = self.kickoff_formation(g.numel(), kicker)
                w.set_robots(g, pose)
                w.set_ball(g, ball)
                w.reset_counters(g)
                w.score[g], w.t[g] = keep, t
                if self.vision is not None:
                    self.vision.reset(g)
        o = (out & (goal == 0)).nonzero().flatten()
        if o.numel():
            w.set_ball(o, w.restart_position()[o])

    # ------------------------------------------------------------------------------------------- reading
    def dribbler_contact(self):
        """(B, R) the break beam or the dribbler's grip (each robot's own sensor, dribbler_ball_contact)"""
        w, p = self.w, self.w.p
        c, s = torch.cos(w.ryaw), torch.sin(w.ryaw)
        d = w.bp[:, None, :2] - w.rp
        bx, by = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
        zc = (w.bp[:, 2] - p.beam_h).unsqueeze(1)
        rr = torch.sqrt(torch.clamp(p.ball_r ** 2 - zc * zc, min=0.0))
        return w.grip | ((by.abs() < p.cavity_hw) & ((bx - p.beam_x).abs() < rr))

    def state(self):
        """the true state, world frame (no seat receives the other team's or the ball's true state in a match):
        robot_pose (B, R, 3) x, y, yaw; robot_vel (B, R, 3) vx, vy, w; robot_vel_local (B, R, 2) forward, left;
        dribbler_contact, kicker_charge (B, R); ball_pos, ball_vel (B, 3); score (B, 2); t (B,); last_touch (B,):
        robot index, -1 none."""
        w = self.w
        return dict(robot_pose=torch.cat([w.rp, w.ryaw.unsqueeze(-1)], -1).clone(),
                    robot_vel=torch.cat([w.robot_vel_world(), w.aw.unsqueeze(-1)], -1).clone(),
                    robot_vel_local=w.vel_body().clone(), dribbler_contact=self.dribbler_contact(),
                    kicker_charge=w.charge.clone(), ball_pos=w.bp.clone(), ball_vel=w.bv.clone(),
                    score=w.score.clone(), t=w.t.clone(), last_touch=w.last_touch.clone())

    def seen(self):
        """SSL-Vision's tracker output as a seat receives it (40 ms late, noisy, the ball sometimes missed; world
        frame): ball (B, 4) x, y, vx, vy and ball_seen (B,); robots (B, R, 6) x, y, yaw, vx, vy, w and robots_seen
        (B, R), every robot of both teams: a seat's own robots too, as the match gives them (soccer_ssl-12, S14: no own pose
        or velocity in the observation; state() is the true state, a training tool's view)."""
        if self.vision is None:
            raise ValueError("seen(): this twin runs without vision (SSLTwin(..., vision=True))")
        ball, ball_ok, rob, rob_ok = self.vision.tracked(self.w.k)
        return dict(ball=ball.clone(), ball_seen=ball_ok.clone(), robots=rob.clone(), robots_seen=rob_ok.clone())


def mirror(xy):
    """world coordinates (..., 2) or a planar velocity in the other team's frame: x, y -> -x, -y"""
    return -xy


def mirror_pose(pose):
    """poses (..., 3) x, y, yaw in the other team's frame: -x, -y, yaw + pi (wrapped to [-pi, pi))"""
    out = -pose.clone()
    out[..., 2] = torch.remainder(pose[..., 2] + 2 * math.pi, 2 * math.pi) - math.pi
    return out


def _kickoff_spots():
    """the official kick-off spots (sim/world.py _SPOTS_A_KICK / _DEF, team frame), else a plain line-up"""
    try:
        import importlib
        W = importlib.import_module("sim.world")
        return [list(W._SPOTS_A_KICK), list(W._SPOTS_A_DEF)]
    except Exception:  # noqa: BLE001  (sim.world needs core/: absent in a stand-alone copy)
        line = [(-5.6, 0.0)] + [(-1.0 - 0.4 * k, ((-1) ** k) * 0.5 * k) for k in range(1, 11)]
        return [line, line]
