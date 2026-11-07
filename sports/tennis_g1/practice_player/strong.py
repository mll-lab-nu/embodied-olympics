"""tennis_g1's practice player (the default since tennis_g1-9, sport.toml [devworld.practice_player]): our strongest
program, packaged on its own, a black box in its own container (core/practice_player.py); README.md, the practice
player. Since tennis_g1-11 (the unified level rule of 2026-11-06: the official level 3 must not be the practice
player's program) it is the official level 3's networks and timing with a corner aim of its own (AIM_CORNER_P 1.0:
every rally shot at a corner, the left or right one drawn; level 3 aims 0.1), a separate, non-official program
measured stronger than level 3 (screen/pp_record.json); from
tennis_g1-9 to tennis_g1-10 it was the same program as the official level 4 of then (the level 3 of now).

The networks: the c8 rally network (since tennis_g1-10: F3 fine-tuned on the receive) and the S1C2 drop serve
(practice_player/strong_nets.npz, packed by screen/pp_pack.py out of the trained controllers: the same values under
keys of its own) with ATHLETE's joint order, default pose, action scale and gains (practice_player/strong.json); this
file is its own implementation of their forward pass, of the ATHLETE student observation and of the player around
them (the trained player's logic; no official module is imported), and at the same corner aim gives the trained
player's commands bit for bit for the same state (tests/test_npc.py).

Its behaviour:
  what it reads   its robot's state as its seat's view gives it (joints, IMU, pelvis, racket, the referee's serve and
                  point fields) and the ball's true position and velocity in its own frame, which the practice world
                  gives its seat only (state.robot.practice_truth; declared: [devworld.practice_player] truth_state);
                  no images
  timing          it decides every 2 control steps (its every = 2) and returns each command 2 steps after the state it
                  answers (HOLD_STEPS, level 3's delay_steps: the timing its networks were fine-tuned for), the ball
                  flown on to that step (LEAD_STEPS + the act's planning budget L), so in a practice world (L = 0) its
                  command takes effect at decision + 2 as level 3's in a match
  serve           the drop-serve network from the placement, the drop 0.30 m ahead and 0.50 m right of the pelvis,
                  1.3 m high (+-2 cm from its seed); after the strike the rally network, its home on the centre line
                  3.5 m from the net
  receive         the rally network from its placement (the centre of the serve's service court), its home there
                  until its return is struck (its ball state "going to the opponent"), then on the centre line 3.5 m
                  from the net (the home rule, tennis_g1-10)
  rally           the rally network, its landing target 2.5 m beyond the net on the centre line, or with probability
                  AIM_CORNER_P a corner of the opponent's court (0.65 of the half width, 0.75 of the half length)
One act per decision: at its drop the toss (that decision's joints command is not sent, as our reference program's
one-act loop does; level 3 in the platform seat installs both).
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONF = json.loads((HERE / "strong.json").read_text())
N = len(CONF["joints"])                   # 29
DT = 0.01                                 # the control step
G, RHO = 9.81, 1.21                       # gravity, air density (its flight model of the published ball law)
LAGS = (20, 15, 10, 5, 0)                 # the observation's history taps (decisions of 20 ms)
BUF = 25
D_MODEL, HEADS = 128, 4
READY_FROM_NET = 3.5
TARGET_Y = 2.5
DROP = (0.30, 0.50, 1.3)                  # ahead, right of the pelvis; height above the court
DROP_JITTER = 0.02
TOSS_REPEAT_STEPS = 6
CORNER = (0.65, 0.75)

_NETS: dict = {}


def nets() -> dict:
    """{role: {key: float64 array}} of strong_nets.npz (loaded once per process)."""
    if not _NETS:
        with np.load(HERE / "strong_nets.npz", allow_pickle=False) as z:
            for k in z.files:
                role, _, key = k.partition("__")
                _NETS.setdefault(role, {})[key] = z[k].astype(np.float64)
    return _NETS


# ------------------------------------------------------------------------------------------------ the network
def _erf(x):
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * \
        np.exp(-a * a)
    return s * y


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


def _norm(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


class Net:
    """A transformer over the 5-tap state and ball history, then an MLP (ATHLETE's actor): obs (631) -> 29 actions."""

    def __init__(self, role: str):
        self.p = nets()[role]

    def _lin(self, v, k):
        return v @ self.p[f"{k}.weight"].T + self.p[f"{k}.bias"]

    def _z(self, v, k):
        return (v - self.p[f"{k}.mean"]) / (self.p[f"{k}.std"] + 1e-2)

    def __call__(self, x) -> np.ndarray:
        p = self.p
        x = np.asarray(x, np.float64).reshape(-1)
        cur, st, bh = x[:136], x[136:136 + 465].reshape(5, 93), x[601:631]
        ball = np.concatenate([bh[:15].reshape(5, 3), bh[15:30].reshape(5, 3)], -1)
        tok = self._lin(self._z(st, "state_norm"), "state_input") + p["student_position"].reshape(5, D_MODEL) + \
            self._lin(self._z(ball, "ball_norm"), "ball_input")
        hd = D_MODEL // HEADS
        for i in range(2):
            pre = f"encoder.layers.{i}."
            qkv = tok @ p[pre + "self_attn.in_proj_weight"].T + p[pre + "self_attn.in_proj_bias"]
            q, k, v = qkv[:, :D_MODEL], qkv[:, D_MODEL:2 * D_MODEL], qkv[:, 2 * D_MODEL:]
            heads = []
            for h in range(HEADS):
                sl = slice(h * hd, (h + 1) * hd)
                att = q[:, sl] @ k[:, sl].T / math.sqrt(hd)
                att = np.exp(att - att.max(-1, keepdims=True))
                att /= att.sum(-1, keepdims=True)
                heads.append(att @ v[:, sl])
            sa = np.concatenate(heads, -1) @ p[pre + "self_attn.out_proj.weight"].T + p[pre + "self_attn.out_proj.bias"]
            tok = _norm(tok + sa, p[pre + "norm1.weight"], p[pre + "norm1.bias"])
            ff = self._lin(_gelu(self._lin(tok, pre + "linear1")), pre + "linear2")
            tok = _norm(tok + ff, p[pre + "norm2.weight"], p[pre + "norm2.bias"])
        z = _norm(tok[-1], p["intent_norm.weight"], p["intent_norm.bias"])
        h = np.concatenate([self._z(cur, "obs_norm"), z])
        for k in ("mlp.0", "mlp.2", "mlp.4"):
            h = _elu(self._lin(h, k))
        return self._lin(h, "mlp.6")


# ------------------------------------------------------------------------------------------------ the observation
def _rot(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _taps(buf, lags):
    vals = list(buf)
    n = len(vals) - 1
    return np.concatenate([vals[max(0, n - lag)] for lag in lags])


def _rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Obs:
    """The ATHLETE student observation (631 numbers) and the action map q_target = q0 + scale * action."""

    def __init__(self, landing_startup=(5.0, 0.0)):
        self.q0 = np.array(CONF["q0"], float)
        self.scale = np.array(CONF["scale"], float)
        self.kp = np.array(CONF["kp"], float)
        self.kd = np.array(CONF["kd"], float)
        self.landing_startup = np.asarray(landing_startup, float)
        self.last_action = np.zeros(N)

    def reset(self, root_pos, root_quat):
        R = _rot(root_quat)
        fwd = R[:, 0].copy()
        fwd[2] = 0.0
        self.fwd = fwd / np.linalg.norm(fwd[:2])
        left = np.array([-self.fwd[1], self.fwd[0], 0.0])
        self.origin = np.array([root_pos[0], root_pos[1], 0.0])
        self.target_w = self.origin + self.fwd * self.landing_startup[0] + left * self.landing_startup[1]
        self.target_w[2] = 0.0
        self.state_h = deque(maxlen=BUF)
        self.bp_b, self.bv_b = deque(maxlen=BUF), deque(maxlen=BUF)
        self.bp_w, self.bv_w = deque(maxlen=BUF), deque(maxlen=BUF)
        self.last_action = np.zeros(N)

    def target(self, xy):
        self.target_w = np.array([xy[0], xy[1], 0.0])

    def __call__(self, root_pos, root_quat, ang_vel_b, q, qd, ball_p, ball_v, sweet_p_w, sweet_relv_b, global_root):
        root_pos = np.asarray(root_pos, float)
        R = _rot(root_quat)
        Rt = R.T
        g_b = Rt @ np.array([0.0, 0.0, -1.0])
        qrel = np.asarray(q, float) - self.q0
        a = self.last_action
        ang = np.asarray(ang_vel_b, float)
        qd = np.asarray(qd, float)
        self.state_h.append(np.concatenate([ang, g_b, qrel, qd, a]))
        bp, bv = np.asarray(ball_p, float), np.asarray(ball_v, float)
        self.bp_b.append(Rt @ (bp - root_pos))
        self.bv_b.append(Rt @ bv)
        self.bp_w.append(bp.copy())
        self.bv_w.append(bv.copy())
        yaw = np.arctan2(R[1, 0], R[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        head = (np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ self.fwd)[:2]
        land = (Rt @ (self.target_w - root_pos))[:2]
        cur = np.concatenate([ang, qrel, qd, a, land, _taps(self.bp_b, LAGS), _taps(self.bv_b, LAGS),
                              np.asarray(sweet_relv_b, float), g_b, Rt @ (np.asarray(sweet_p_w, float) - root_pos),
                              head, np.asarray(global_root, float)])
        sh = _taps(self.state_h, LAGS)
        P = _taps(self.bp_w, LAGS).reshape(5, 3)
        V = _taps(self.bv_w, LAGS).reshape(5, 3)
        ib = np.concatenate([((P - root_pos) @ R).reshape(-1), (V @ R).reshape(-1)])
        o = np.concatenate([cur, sh, ib]).astype(np.float32)
        assert o.shape == (631,)
        return o


# ------------------------------------------------------------------------------------------------ the ball, the racket
class Flight:
    """The published ball law without spin: gravity, quadratic drag and the court bounce (the spec's ball)."""

    def __init__(self, ball: dict):
        self.r = float(ball["radius_m"])
        self.k = 0.5 * RHO * float(ball["drag_cd"]) * math.pi * self.r ** 2 / float(ball["mass_kg"])
        self.e = float(ball["court_restitution"])
        self.mu = float(ball.get("court_friction") or 0.6)
        self.ret = ball.get("tangent_retention")

    def fly(self, p, v, t: float, h: float = 0.002):
        p, v = np.array(p, float), np.array(v, float)
        for _ in range(max(0, int(round(t / h)))):
            a = np.array([0.0, 0.0, -G]) - self.k * np.linalg.norm(v) * v
            v = v + a * h
            p = p + v * h
            if p[2] < self.r and v[2] < 0:
                p[2] = self.r
                vz = -v[2]
                if self.ret is not None:
                    v[:2] *= float(self.ret)
                else:
                    vt = np.linalg.norm(v[:2])
                    if vt > 1e-9:
                        dv = min(self.mu * (1.0 + self.e) * vz, (2.0 / 7.0) * vt)
                        v[:2] *= (vt - dv) / vt
                v[2] = self.e * vz
        return p, v


class Racket:
    """The racket's sweet-spot velocity from the joints alone, in the pelvis frame (its own model of the robot,
    practice_player/g1_kin.xml: the hand_center site's Jacobian over the 29 joint columns times qd)."""

    def __init__(self, site: str = "hand_center"):
        import mujoco as mj
        self.mj = mj
        self.m = mj.MjModel.from_xml_path(str(HERE / "g1_kin.xml"))
        self.d = mj.MjData(self.m)
        self.site = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_SITE, site)
        jid = [mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, n) for n in CONF["joints"]]
        assert self.site >= 0 and min(jid) >= 0
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([self.m.jnt_dofadr[j] for j in jid])
        free = [j for j in range(self.m.njnt) if self.m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE]
        self.root = int(self.m.jnt_qposadr[free[0]]) if free else None
        self.jac = np.zeros((3, self.m.nv))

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


# ------------------------------------------------------------------------------------------------ the player
class Brain:
    """One decision every 2 control steps on its state and the true ball: [toss?, joints] (the trained player's logic)."""

    def __init__(self, spec: dict, seed: int = 0, lead: int = 2, aim_corner_p: float = 0.1, racket=None):
        self.obs = Obs()
        self.rally, self.serve_net = Net("rally"), Net("serve")
        court = spec["court"]
        self.L, self.W = float(court["half_length"]), float(court["singles_half_width"])
        self.S = float(court["service_line"])
        self.r = float(spec["ball"]["radius_m"])
        pd = spec["interface"]["pd"]
        cap = lambda x: np.inf if x is None else np.array(x, float)
        self.kp = np.minimum(self.obs.kp, cap(pd.get("kp_max")))
        self.kd = np.minimum(self.obs.kd, cap(pd.get("kd_max")))
        self.racket = racket if racket is not None else Racket()
        self.flight = Flight(spec["ball"])
        self.lead = int(lead)
        self.rng = np.random.default_rng(int(seed))
        self.aim = float(aim_corner_p)
        self.style_rng = np.random.default_rng([int(seed), 7177]) if self.aim else None
        self.point = None
        self.use_serve = self.tossed = self.struck = False
        self.toss_k = None
        self.R0 = _rotz(math.pi / 2)              # its own frame: facing the net (+y)
        self.fwd = self.R0[:, 0].copy()
        self.coming = None                        # the incoming flight its shot's target belongs to
        self.receiving = False                    # the receiver of the point before its return (the home rule)
        self.stats = {"decisions": 0, "tosses": 0, "ball_true": 0, "ball_none": 0, "corner_shots": 0}

    def _anchor(self, st):
        pel, quat = np.array(st["pelvis"]["pos"], float), np.array(st["imu"]["quat"], float)
        self.p0 = pel.copy()
        self.p0_place = pel.copy()
        self.obs.reset(self.p0, quat)
        self.server = bool(st.get("you_serve"))
        self.use_serve = self.server
        self.tossed = self.struck = False
        self.toss_k = None
        self.receiving = not self.server
        if self.server:
            self._serve_target(st)
        else:
            self.obs.target((0.0, TARGET_Y))

    def _serve_target(self, st):
        half = (st.get("serve") or {}).get("half", "right")
        self.obs.target((-self.W / 2 if half == "right" else self.W / 2, self.S / 2))

    def _serve_phases(self, st, cmds, k):
        ph = (st.get("serve") or {}).get("phase")
        if not self.server:
            return
        if ph in ("waiting", "open") and (self.tossed or self.struck):     # a fault, a let, a drop that fell
            self.use_serve = True
            self.p0 = self.p0_place.copy()
            self._serve_target(st)
            self.tossed = self.struck = False
            self.toss_k = None
        if ph == "open" and not self.struck and (self.toss_k is None or k - self.toss_k > TOSS_REPEAT_STEPS):
            self.toss_k = k
            pel = np.array(st["pelvis"]["pos"], float)
            jx, jy = self.rng.uniform(-DROP_JITTER, DROP_JITTER, 2)
            pos = [float(pel[0] + DROP[1] + jx), float(min(pel[1] + DROP[0] + jy, -self.L - self.r - 0.02)),
                   float(DROP[2])]
            cmds.append({"type": "toss", "pos": [round(x, 5) for x in pos], "height": 0.0})
            self.stats["tosses"] += 1
        if ph == "tossed":
            self.tossed = True
            self.toss_k = None
        if ph == "done" and self.tossed and not self.struck and st.get("ball_in_play"):
            self.struck = True
            self.use_serve = False
            self.p0[:2] = (0.0, -READY_FROM_NET)
            self.obs.target((0.0, TARGET_Y))

    def _aim(self, st):
        """A new flight coming to it: this shot's target, a corner with probability aim_corner_p, else the centre."""
        if st.get("ball_state") != "coming to you":
            return
        played = int(round(float(st.get("t_since_played") or 0.0) / DT))
        key = (st.get("point"), int(st.get("step") or 0) - played)
        if key == self.coming:
            return
        self.coming = key
        r = self.style_rng
        if r.random() < self.aim:
            self.obs.target((float(r.choice((-1.0, 1.0))) * CORNER[0] * self.W, CORNER[1] * self.L))
            self.stats["corner_shots"] += 1
        else:
            self.obs.target((0.0, TARGET_Y))

    def decide(self, k: int, st: dict, truth=None) -> list:
        """truth: (position, velocity) of the ball in its frame at step k, or None (none given, or the ball parked)."""
        self.stats["decisions"] += 1
        rob = st.get("robot") or {}
        if st.get("point") != self.point:
            self.point = st.get("point")
            self._anchor(st)
        cmds: list = []
        self._serve_phases(st, cmds, int(k))
        if self.receiving and st.get("ball_state") == "going to the opponent":
            self.receiving = False                # its return struck: its home moves to the ready spot
            self.p0[:2] = (0.0, -READY_FROM_NET)
        if rob.get("fallen") or rob.get("reflex"):
            return []
        est = None if truth is None else self.flight.fly(np.asarray(truth[0], float), np.asarray(truth[1], float),
                                                         self.lead * DT)
        if self.style_rng is not None and not self.use_serve:
            self._aim(st)
        rp = np.array(st["pelvis"]["pos"], float)
        if est is None:
            self.stats["ball_none"] += 1
            bp = self.p0 + 6.0 * self.fwd + np.array([0.0, 0.0, 0.9 - self.p0[2]])
            bv = np.zeros(3)
        else:
            self.stats["ball_true"] += 1
            bp, bv = est
        q, qd = np.array(st["q"], float), np.array(st["qd"], float)
        relv = self.racket(q, qd)
        gr = np.r_[(self.R0.T @ (rp - self.p0))[:2], rp[2]]
        o = self.obs(rp, st["imu"]["quat"], st["imu"]["gyro"], q, qd, bp, bv, st["racket_pos"], relv, gr)
        a = (self.serve_net if self.use_serve else self.rally)(o).astype(float)
        self.obs.last_action = a
        qt = self.obs.q0 + self.obs.scale * a
        cmds.append({"type": "joints", "q": [round(float(x), 5) for x in qt],
                     "kp": [round(float(x), 4) for x in self.kp], "kd": [round(float(x), 4) for x in self.kd]})
        return cmds


def truth_of(st: dict):
    """The true ball of its seat's view (state.robot.practice_truth), or None (parked, or not given)."""
    t = (st.get("robot") or {}).get("practice_truth")
    if not isinstance(t, dict) or t.get("parked") or t.get("ball_pos") is None:
        return None
    return np.asarray(t["ball_pos"], float), np.asarray(t["ball_vel"], float)


class StrongPartner:
    """The practice player's interface (core/local.py's player: StrongPartner(spec, seat, seed).act(view))."""
    HOLD_STEPS = 2                        # its commands 2 control steps after the state they answer (level 3's)
    LEAD_STEPS = 2                        # its ball flown on to that step
    AIM_CORNER_P = 1.0                    # its own corner aim (level 3's: 0.1; tennis_g1-11: the strongest of 0.1-1.0)

    def __init__(self, spec: dict, seat: str, seed: int = 0):
        act = spec.get("action") or spec.get("timing") or {}
        lead = int(act.get("layer_delay_steps", 0) or 0)
        self.brain = Brain(spec, seed=seed, lead=lead + self.LEAD_STEPS, aim_corner_p=self.AIM_CORNER_P)
        self.stats = self.brain.stats
        self.stats.update(sent=0, no_truth=0)
        self.held: list = []              # [(due step, point, body)]

    def act(self, view):
        st = view.get("state") or {}
        if st.get("world") not in (None, "running") or st.get("step") is None or "q" not in st:
            return None
        k = int(st["step"])
        t = (st.get("robot") or {}).get("practice_truth")
        if not isinstance(t, dict):
            self.stats["no_truth"] += 1
        cmds = self.brain.decide(k, st, truth=truth_of(st))
        toss = [c for c in cmds if c["type"] == "toss"]
        body = toss[0] if toss else next((c for c in cmds if c["type"] == "joints"), None)
        point = st.get("point")
        self.held = [h for h in self.held if h[1] == point]      # a point's commands never carry over
        if body is not None:
            self.held.append((k + self.HOLD_STEPS, point, body))
        for i, h in enumerate(self.held):
            if h[0] <= k:
                self.stats["sent"] += 1
                return self.held.pop(i)[2]
        return None

    def review(self, reply):
        return "practice player", "same program"


class StrongCorners(StrongPartner):
    """A selectable variant: the same program aiming one rally shot in five at a corner (aim 0.2; the default's
    aim since tennis_g1-11 is 1.0, measured stronger)."""
    AIM_CORNER_P = 0.2
