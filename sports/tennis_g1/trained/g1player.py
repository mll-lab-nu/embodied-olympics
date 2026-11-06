"""The trained G1 tennis player on a seat's interface (tennis_g1): the platform's opponents L1-L3 (in the
world's plugin, sim/platform_side.py) and our reference program (builtin_players.TrainedReference) run this same code.

Each decision (every 2 control steps, 50 Hz) it reads what a seat reads: the state of the observation (its robot's
joints, IMU, pelvis, racket position, the referee's serve and point fields; state latency 0) and the camera frames a
seat's observe delivers (the newest taken camera_latency_steps before the decision), or, for L3 only (level 4 until tennis_g1-10), the
ball's true state. It answers with a seat's joint-level commands: joints {q, kp, kd} (the policies' own gains)
and its drop serve's toss {pos, height 0}.

    Player(spec, rally="rally_f3", serve="serve_s1c2", seed=0, kin=..., ball_lead_steps=L)   (rally: the level's network)
    Player.decide(k, state, frames=[(step, [tile per camera]), ...], truth=None) -> [commands]

How it plays (the training harness's game driver, eo/train/harness/g1game_drive.py, on the seat's information):
  every point     at its placement the policy's frame is anchored on the robot (facing the net); the policies act
                  from the placement on (the first joints command takes the legs from the walker)
  receive         (tennis_g1-10, the home rule) the receiver's policy home stays at its placement (the centre of the
                  serve's service court, sim/court.py) until its return is struck ("going to the opponent"), then
                  moves to the ready spot (the centre line, 3.5 m from the net), as the server's home after its serve
  serve           the drop-serve network (S1C2) from the placement; the drop 0.30 m ahead and 0.50 m right of the
                  pelvis, 1.3 m high, height 0, at least 0.0535 m behind the baseline (+-2 cm of the seeded jitter),
                  sent whenever the serve is open; after its strike the rally network with its home at the ready
                  spot (the centre line, 3.5 m from the net); after a fault, a let or a drop that fell, the serve
                  network again from the placement
  rally/return    the rally network, its landing target 2.5 m beyond the net on the centre line
  the ball        cameras: camball.Tracker (detections in both cameras, triangulated, fitted, flown forward to the
                  decision step + ball_lead_steps: the step its command takes effect; the levels and the reference
                  program 2 = L + their own 2-step timing (sim/platform_side.py LEVELS ball_lead_steps,
                  builtin_players.TrainedReference.BALL_LEAD_STEPS; tennis_g1-4/5: D + L = 2); the F networks were
                  fine-tuned with a random command delay of 0-3 control steps); no estimate yet: the harness's
                  stand-in ball (6 m ahead, 0.9 m high, at rest); truth (L3): the true ball of the decision step,
                  flown on by ball_lead_steps
"""
from __future__ import annotations

import math

import numpy as np

import camball as CB
import g1policy as GP

DT = 0.01
READY_FROM_NET = 3.5          # the rally policy's home: the centre line, 3.5 m from the net
TARGET_X = 2.5                # the rally landing target beyond the net (m)
DROP = (0.30, 0.50, 1.3)      # the trained drop: ahead, right of the pelvis; height above the court
DROP_JITTER = 0.02
TOSS_REPEAT_STEPS = 6         # a toss not seen taken (the serve still "open") is sent again only after this many steps
CORNER = (0.65, 0.75)         # a corner target (aim_corner_p): +-0.65 of the half width, 0.75 of the half length deep
                              # (the rally networks' training corners, eo/train/env/tennis_env.py _new_target)


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Player:
    def __init__(self, spec: dict, rally: str = "rally_f3", serve: str = "serve_s1c2", seed: int = 0, kin=None,
                 ball_lead_steps: int = 0, cams=None, aim_corner_p: float = 0.0, ball_noise_m: float = 0.0):
        """aim_corner_p, ball_noise_m (tennis_g1-8, a level's style; 0: none, the behaviour before them): each rally
        shot (the serve excluded) aims at a corner (CORNER, the side drawn) with probability aim_corner_p, else at
        the centre target; and its ball estimate in a rally carries a bias drawn once per incoming flight (position
        sigma ball_noise_m, velocity sigma 2 x ball_noise_m per second): a misjudged ball, not jitter. Both draw from a
        stream of their own (seed), never from the serve's, so a level without them plays as before."""
        self.pol = GP.Policy(rally)
        self.serve_net = GP.Actor(serve) if serve else None
        court = spec["court"]
        self.L, self.W = float(court["half_length"]), float(court["singles_half_width"])
        self.S = float(court["service_line"])
        self.r = float(spec["ball"]["radius_m"])
        pd = spec["interface"]["pd"]                 # the policies' own gains (ATHLETE's m14_11: kp = armature (2 pi
        cap = lambda x: np.inf if x is None else np.array(x, float)   # 10 Hz)^2, kd 0.9-6.3), sent with every joints
        self.kp = np.minimum(self.pol.kp, cap(pd.get("kp_max")))      # command: the body's defaults never apply to
        self.kd = np.minimum(self.pol.kd, cap(pd.get("kd_max")))      # them; the caps (#417: kp_max the stability
                                                                        # bound, kd_max none) are far above them
        self.kin = kin
        self.lead = int(ball_lead_steps)
        self.rng = np.random.default_rng(int(seed))
        cams = cams if cams is not None else [CB.Cam(c) for c in spec.get("cameras", [])]
        self.tracker = CB.Tracker(cams, CB.BallSim(spec["ball"]), half_length=self.L)
        self.point = None
        self.use_serve = False
        self.tossed = False
        self.struck = False
        self.toss_k = None
        self.yaw0 = math.pi / 2                    # own frame: facing the net (+y)
        self.R0 = rotz(self.yaw0)
        self.fwd = self.R0[:, 0].copy()
        self.stats = {"decisions": 0, "tosses": 0, "ball_est": 0, "ball_none": 0, "frames": 0}
        self.aim_corner_p, self.ball_noise_m = float(aim_corner_p), float(ball_noise_m)
        self.style_rng = np.random.default_rng([int(seed), 7177]) if (self.aim_corner_p or self.ball_noise_m) else None
        self.flight = None                         # the incoming flight the style's target and bias belong to
        self.bias = None
        self.receiving = False                     # the receiver of the point before its return (the home rule)

    # ------------------------------------------------------------------ the point's anchor and the phases
    def _anchor(self, st):
        pel, quat = np.array(st["pelvis"]["pos"], float), np.array(st["imu"]["quat"], float)
        self.p0 = pel.copy()
        self.p0_place = pel.copy()
        self.pol.reset(self.p0, quat)
        self.server = bool(st.get("you_serve"))
        self.use_serve = self.server and self.serve_net is not None
        self.tossed = self.struck = False
        self.toss_k = None
        self.receiving = not self.server
        if self.server:
            self._serve_target(st)
        else:
            self.pol.set_target_w((0.0, TARGET_X))

    def _serve_target(self, st):
        half = (st.get("serve") or {}).get("half", "right")
        self.pol.set_target_w((-self.W / 2 if half == "right" else self.W / 2, self.S / 2))

    def _recentre(self, st):
        """The home rule (tennis_g1-10): the receiver's home, its placement, moves to the ready spot once its return
        is on the way (the referee's ball state "going to the opponent": its return struck), as the server's moves
        after its serve's strike (_phases)."""
        if self.receiving and st.get("ball_state") == "going to the opponent":
            self.receiving = False
            self.p0[:2] = (0.0, -READY_FROM_NET)

    def _phases(self, st, cmds, k=0):
        sv = st.get("serve") or {}
        ph = sv.get("phase")
        if not self.server:
            return
        if ph in ("waiting", "open") and (self.tossed or self.struck):     # a fault, a let, a drop that fell:
            self.use_serve = self.serve_net is not None                    # the serve network again
            self.p0 = self.p0_place.copy()
            self._serve_target(st)
            self.tossed = self.struck = False
            self.toss_k = None
        if ph == "open" and not self.struck and (self.toss_k is None or k - self.toss_k > TOSS_REPEAT_STEPS):
            self.toss_k = k                      # one toss per try: a player that schedules its commands later
            pel = np.array(st["pelvis"]["pos"], float)   # still sees "open" for its delay (tennis_g1-6)
            jx, jy = self.rng.uniform(-DROP_JITTER, DROP_JITTER, 2)
            pos = [float(pel[0] + DROP[1] + jx), float(min(pel[1] + DROP[0] + jy, -self.L - self.r - 0.02)),
                   float(DROP[2])]
            cmds.append({"type": "toss", "pos": [round(x, 5) for x in pos], "height": 0.0})
            self.stats["tosses"] += 1
        if ph == "tossed":
            self.tossed = True
            self.toss_k = None
        if ph == "done" and self.tossed and not self.struck and st.get("ball_in_play"):
            self.struck = True                   # the serve struck: the rally network, its home at the ready spot
            self.use_serve = False
            self.p0[:2] = (0.0, -READY_FROM_NET)
            self.pol.set_target_w((0.0, TARGET_X))

    # ------------------------------------------------------------------ a level's style (aim, misjudged balls)
    def _style(self, st, est):
        """A new flight coming to it: draw this shot's target (a corner with aim_corner_p, else the centre target)
        and the flight's estimate bias (ball_noise_m); the estimate returned carries the bias."""
        if st.get("ball_state") == "coming to you":
            played = int(round(float(st.get("t_since_played") or 0.0) / DT))
            key = (st.get("point"), int(st.get("step") or 0) - played)
            if key != self.flight:
                self.flight = key
                r = self.style_rng
                if self.aim_corner_p and r.random() < self.aim_corner_p:
                    self.pol.set_target_w((float(r.choice((-1.0, 1.0))) * CORNER[0] * self.W, CORNER[1] * self.L))
                else:
                    self.pol.set_target_w((0.0, TARGET_X))
                self.bias = (r.normal(0.0, self.ball_noise_m, 3), r.normal(0.0, 2.0 * self.ball_noise_m, 3)) \
                    if self.ball_noise_m else None
        if est is None or self.bias is None:
            return est
        return np.asarray(est[0], float) + self.bias[0], np.asarray(est[1], float) + self.bias[1]

    # ------------------------------------------------------------------ the ball
    def _ball(self, k, st, frames, truth, detections=None):
        played = int(k) - int(round(float(st.get("t_since_played") or 0.0) / DT))
        bs = st.get("ball_state")
        self.tracker.new_flight((st.get("point"), played), k_hit=played,
                                toward="you" if bs == "coming to you" else "opponent" if bs == "going to the opponent"
                                else None)
        if truth is not None:                            # (L3) the true ball, flown on to the effect step
            p, v = truth
            return self.tracker.sim.fly(np.asarray(p, float), np.asarray(v, float), self.lead * DT)
        for kf, tiles in frames or ():
            if int(kf) >= played:
                self.tracker.add_frame(int(kf), tiles)
                self.stats["frames"] += 1
        for kf, uvs in detections or ():                 # frames detected ahead (the platform's pipeline)
            if int(kf) >= played:
                self.tracker.add_detections(int(kf), uvs)
                self.stats["frames"] += 1
        est = self.tracker.estimate(int(k) + self.lead)
        if est is None:
            return None
        return est

    # ------------------------------------------------------------------ one decision
    def decide(self, k: int, st: dict, frames=None, truth=None, truth_parked=False, detections=None) -> list:
        self.stats["decisions"] += 1
        rob = st.get("robot") or {}
        if st.get("point") != self.point:
            self.point = st.get("point")
            self._anchor(st)
        cmds: list = []
        self._phases(st, cmds, int(k))
        self._recentre(st)
        if rob.get("fallen") or rob.get("reflex"):
            return []                            # the referee refuses commands now
        est = None if truth_parked else self._ball(k, st, frames, truth, detections)
        if self.style_rng is not None and not self.use_serve:
            est = self._style(st, est)
        self.last_est = est
        rp = np.array(st["pelvis"]["pos"], float)
        if est is None:
            self.stats["ball_none"] += 1
            bp = self.p0 + 6.0 * self.fwd + np.array([0.0, 0.0, 0.9 - self.p0[2]])
            bv = np.zeros(3)
        else:
            self.stats["ball_est"] += 1
            bp, bv = est
        q, qd = np.array(st["q"], float), np.array(st["qd"], float)
        relv = self.kin(q, qd) if self.kin is not None else np.zeros(3)
        gr = np.r_[(self.R0.T @ (rp - self.p0))[:2], rp[2]]
        o = self.pol.obs(rp, st["imu"]["quat"], st["imu"]["gyro"], q, qd, bp, bv, st["racket_pos"], relv, gr)
        if self.use_serve:
            a = self.serve_net(o).astype(float)
            self.pol.last_action = a
            qt = self.pol.q0 + self.pol.scale * a
        else:
            qt, _ = self.pol.act(o)
        cmds.append({"type": "joints", "q": [round(float(x), 5) for x in qt],
                     "kp": [round(float(x), 4) for x in self.kp], "kd": [round(float(x), 4) for x in self.kd]})
        return cmds


class Kin:
    """The racket's sweet-spot velocity from the joints alone, in the pelvis frame (the policy's sweet_relv_b: the
    Jacobian of the hand_center site over the 29 joint columns times qd, with the pelvis at the identity: equal to
    R^T J_joints qd at any pelvis pose). `model`: a MuJoCo model of the robot with its racket (the toolkit's
    g1_robot_sim.robot_xml())."""

    def __init__(self, model, site: str = "hand_center"):
        import mujoco as mj
        self.mj, self.m = mj, model
        self.d = mj.MjData(model)
        self.site = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, site)
        jid = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n) for n in GP.JOINTS]
        assert self.site >= 0 and min(jid) >= 0
        self.qadr = np.array([model.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([model.jnt_dofadr[j] for j in jid])
        free = [j for j in range(model.njnt) if model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE]
        self.root = int(model.jnt_qposadr[free[0]]) if free else None
        self.jac = np.zeros((3, model.nv))

    def __call__(self, q, qd):
        mj, d = self.mj, self.d
        d.qpos[:] = self.m.qpos0
        if self.root is not None:
            d.qpos[self.root:self.root + 7] = (0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0)
        d.qpos[self.qadr] = q
        mj.mj_kinematics(self.m, d)
        mj.mj_comPos(self.m, d)
        mj.mj_jacSite(self.m, d, self.jac, None, self.site)
        return self.jac[:, self.vadr] @ np.asarray(qd, float)
