"""The official world (sim/world.py, MuJoCo) behind the twin's interface, for parity tests and sim-to-sim transfer.

numpy + MuJoCo only (no torch): run it with the match's python (`python3` in the seat: MuJoCo 3.3.7), the twin with
/opt/train/bin/python. The robots get the same RobotCommand through the official firmware (World.execute(..., "radio"),
the Engineer track's path); the referee is switched off (physics only: a drill ends on its own goal / out checks).

    ow = OfficialWorld(n_blue=1, n_yellow=1, seed=0, vision=True)
    ow.set_robots([(x, y, yaw), ...]); ow.set_ball(x, y, z=None, vel=(vx, vy, vz))
    ow.command([(forward, left, angular, kick_speed, kick_angle, dribbler_speed) or None, ...])   # None: no command
    ow.step(); s = ow.state()
"""
from __future__ import annotations

import math
import sys

import numpy as np

from . import params as P


def _official():
    M = P.official_modules()
    import importlib
    W = importlib.import_module("sim.world")
    D = importlib.import_module("sim.division")
    return W, D, M


class OfficialWorld:
    def __init__(self, n_blue=1, n_yellow=0, seed=0, vision=False, kick_noise=True, division="A"):
        W, D, M = _official()
        D.use(division)
        if n_yellow and n_yellow != n_blue:
            raise ValueError("the official world builds the same team size for both teams (or one team)")
        teams = ("blue", "yellow") if n_yellow else ("blue",)
        self.W, self.M = W, M
        self.w = W.World(seed=seed, n_per_team=n_blue, ssl_vision=bool(vision), teams=teams)
        self.w.referee.update = lambda snap: []          # physics only (drills judge goals / outs themselves)
        self.ids = [("blue", i) for i in range(n_blue)] + [("yellow", i) for i in range(n_yellow)]
        if not kick_noise:
            for rig in self.w.rigs.values():
                rig.kicker.sigma_rel, rig.kicker.sigma_play = 0.0, 0.0
        self.F = M["field"]

    @property
    def t(self):
        return float(self.w.data.time)

    def set_robots(self, poses):
        for rid, pose in zip(self.ids, poses):
            self.w._reset_robot(rid, tuple(float(v) for v in pose))
        self.w.mj.mj_forward(self.w.model, self.w.data)

    def set_ball(self, x, y, z=None, vel=(0.0, 0.0, 0.0)):
        r = self.M["ball"].RADIUS
        v = list(vel) + [0.0] * (3 - len(vel))
        self.w.ball.place(float(x), float(y), r if z is None else float(z), vel=tuple(float(a) for a in v))
        if len(vel) >= 2 and (z is None or z <= r + 1e-9):     # a rolling ball (no slip), as the twin's set_ball
            self.w.ball.set_velocity(tuple(float(a) for a in v), spin=(-v[1] / r, v[0] / r, 0.0))
        self.w.mj.mj_forward(self.w.model, self.w.data)

    def command(self, cmds):
        """one RobotCommand per robot (ids order): (forward, left, angular, kick_speed, kick_angle, dribbler_speed),
        or None for no command this step (the previous one ages and lapses after 0.1 s)."""
        out = []
        for rid, c in zip(self.ids, cmds):
            if c is None:
                out.append(None)
                continue
            f, l, a, ks, ka, rpm = (float(v) for v in c)
            out.append(self.w.execute(rid[0], rid[1], "radio", dict(move=[f, l, a], kick_speed=ks, kick_angle=ka,
                                                                    dribbler_speed=rpm)))
        return out

    def step(self):
        self.w.step()

    def state(self) -> dict:
        w = self.w
        rob, vel, beam, grip, charge = [], [], [], [], []
        for rid in self.ids:
            p, v = w.robot_pose(rid)
            rob.append(p)
            vel.append(v)
            st = w.rigs[rid].state()
            beam.append(bool(st["ball_in_beam"]))
            grip.append(bool(st["dribbler_engaged"]))
            charge.append(float(st["kicker_charge"]))
        b = w.ball
        return dict(t=self.t, robots=np.array(rob), robot_vel=np.array(vel), ball=np.array(b.pos, float).copy(),
                    ball_vel=np.array(b.vel, float).copy(), beam=beam, grip=grip, charge=charge)

    def tracked(self):
        """the seat's tracker (World's SSL-Vision, 40 ms late): ball (x, y, vx, vy) or None, robots {(team, id): (x, y,
        phi, vx, vy, w)} in the world frame, metres"""
        V = self.w.ssl_vision
        fr = V.tracked(self.w.k)
        ball = None
        if fr["balls"]:
            bb = fr["balls"][0]
            ball = (bb["pos"]["x"], bb["pos"]["y"], bb["vel"]["x"], bb["vel"]["y"])
        robots = {}
        for r in fr["robots"]:
            key = (r["robot_id"]["team"].lower(), int(r["robot_id"]["id"]))
            robots[key] = (r["pos"]["x"], r["pos"]["y"], r["orientation"], r["vel"]["x"], r["vel"]["y"],
                           r["vel_angular"])
        return ball, robots

    def goal_or_out(self):
        """(goal side +1 / -1 / 0, out) by the official field's rules (sim/field.py in_goal / outside_field)"""
        x, y, z = (float(a) for a in self.w.ball.pos)
        g = self.F.in_goal(x, y, z)
        return g, (g == 0 and self.F.outside_field(x, y))


def numpy_obs(ow: OfficialWorld, team_idx, ball=None, others=None, half_l=6.0, half_w=4.5, speed=3.0,
              yaw_rate=20.0):
    """SSLTwinEnv's observation vector (env.py _obs, blue team) built from the official world: own robots from
    their own sensors (exact pose, velocity, break beam, charge), the ball and the other robots from `ball` / `others`
    (the tracker's view by default). Pure numpy: a policy trained in the twin runs here unchanged."""
    w = ow.w
    if ball is None:
        trk_ball, trk_rob = ow.tracked()
    else:
        trk_ball, trk_rob = ball, others or {}
    out = []
    for i in team_idx:
        rid = ow.ids[i]
        (x, y, yaw), _ = w.robot_pose(rid)
        st = w.rigs[rid].state()
        vb = st["vel_body"]
        c, s = math.cos(yaw), math.sin(yaw)
        if trk_ball is None:
            bx = by = bvx = bvy = 0.0
            ok = 0.0
        else:
            bx, by, bvx, bvy = trk_ball
            ok = 1.0
        rx, ry = bx - x, by - y
        gx, gy = half_l - x, -y
        f = [x / half_l, y / half_w, c, s, vb[0] / speed, vb[1] / speed, vb[2] / yaw_rate,
             float(st["ball_in_beam"] or st["dribbler_engaged"]), float(st["kicker_charge"]),
             (c * rx + s * ry) / 3.0, (-s * rx + c * ry) / 3.0, bx / half_l, by / half_w, bvx / 5.0, bvy / 5.0, ok,
             (c * gx + s * gy) / 6.0, (-s * gx + c * gy) / 6.0]
        mine = [j for j in range(len(ow.ids)) if j != i]
        team = rid[0]
        mine = [j for j in mine if ow.ids[j][0] == team] + [j for j in mine if ow.ids[j][0] != team]
        for j in mine:
            oj = ow.ids[j]
            if oj[0] == team:
                (ox, oy, _), (ovx, ovy, _) = w.robot_pose(oj)
                okj = 1.0
            elif oj in trk_rob:
                ox, oy, _, ovx, ovy, _ = trk_rob[oj]
                okj = 1.0
            else:
                ox = oy = ovx = ovy = 0.0
                okj = 0.0
            dx, dy = ox - x, oy - y
            f += [(c * dx + s * dy) / 3.0, (-s * dx + c * dy) / 3.0, ovx / 3.0, ovy / 3.0, okj]
        out.append(f)
    return np.array(out, float)


def base_mass_properties() -> dict:
    """the official robot base's mass properties as MuJoCo has them (the model body.py builds from body.toml): the
    mass and centre of mass of the base's subtree in its own frame (yaw 0, at the origin) and the yaw axis' inertia
    (the mass matrix's yaw diagonal). The twin's base dynamics use these (calib.json "model"; ssltwin.calib --model)."""
    import numpy as np
    ow = OfficialWorld(1, 0, kick_noise=False)
    ow.set_robots([(0.0, 0.0, 0.0)])
    W = ow.w
    rig = W.rigs[ow.ids[0]]
    m, d = W.model, W.data
    W.mj.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    W.mj.mj_fullM(m, M, d.qM)
    va = [int(v) for v in rig.vadr]
    root = int(m.jnt_bodyid[[j for j in range(m.njnt) if m.jnt_dofadr[j] == va[2]][0]])
    com = d.subtree_com[root] - d.xpos[root]
    hull = [g for g in range(m.ngeom) if m.geom_bodyid[g] == root and "hull_main" in (m.geom(g).name or "")]
    return dict(base_mass=float(m.body_subtreemass[root]), base_com_x=float(com[0]), base_com_y=float(com[1]),
                base_inertia=float(M[va[2], va[2]]), hull_friction=float(m.geom_friction[hull[0], 0]),
                hull_solref=[float(x) for x in m.geom_solref[hull[0]]], hull_solimp=[float(x) for x in m.geom_solimp[hull[0]]],
                note="sim.world.World's robot: subtree mass and centre of mass (base frame), mass-matrix yaw diagonal")


if __name__ == "__main__":  # a smoke check: python3 -m ssltwin.official
    if sys.argv[1:2] == ["model"]:
        import json
        print(json.dumps(base_mass_properties()))
        sys.exit(0)
    ow = OfficialWorld(1, 0, kick_noise=False)
    ow.set_robots([(0.0, 0.0, 0.0)])
    for k in range(100):
        ow.command([(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)])
        ow.step()
    print(ow.state()["robots"], file=sys.stderr)
