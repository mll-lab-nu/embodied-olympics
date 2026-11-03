"""The trained G1 tennis controllers (weights.toml; licence and citation: LICENSE.athlete): their weights, loaded only
here, and their numpy forward pass with the ATHLETE student observation (631 numbers) and action map. Pure numpy
(float64, one thread: the same inputs give the same outputs bit for bit), no torch, no onnxruntime: the joint order,
default pose, action scale and gains of ATHLETE's m14_11 ONNX metadata are in meta.json.

    manifest() / path(wid) / arrays(wid)       the weights (sha256 checked against weights.toml)
    Actor(wid)(obs) -> 29 actions               the network
    Policy(rally_wid)                           the observation builder + the rally network: reset, set_target,
                                                obs(...), act(obs) -> (joint targets, actions)

Frames: the policy's "world" is any right-handed frame with z up (we use the player's own court frame); only
relative quantities enter, except the global root term, which the caller gives relative to its anchor."""
from __future__ import annotations

import hashlib
import json
import math
import tomllib
from collections import deque
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parent
META = json.loads((DIR / "meta.json").read_text())
JOINTS = tuple(META["joint_names"])
N = 29
LAGS = (20, 15, 10, 5, 0)                 # the history taps (policy steps of 20 ms)
BUF = 25
D_MODEL, HEADS = 128, 4


def manifest() -> dict:
    return tomllib.loads((DIR / "weights.toml").read_text())


def path(wid: str) -> Path:
    for w in manifest()["weights"]:
        if w["id"] == wid:
            p = DIR / w["file"]
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != w["sha256"]:
                raise ValueError(f"{p}: sha256 {got} != the manifest's {w['sha256']}")
            return p
    raise KeyError(f"no weights {wid!r} in {DIR / 'weights.toml'}")


def arrays(wid: str) -> dict:
    with np.load(path(wid), allow_pickle=False) as z:
        return {k: z[k].astype(np.float64) for k in z.files}


# ------------------------------------------------------------------------------------------------ the network
def _erf(x):
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)                     # Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * \
        np.exp(-a * a)
    return s * y


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


def _layer_norm(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


class Actor:
    """The ATHLETE actor architecture (a 2-layer transformer over the 5-tap state and ball history, then an MLP)."""

    def __init__(self, wid: str):
        self.wid = wid
        self.p = arrays(wid)

    def __call__(self, x) -> np.ndarray:
        p = self.p
        x = np.asarray(x, np.float64).reshape(-1)
        cur, st, bh = x[:136], x[136:136 + 465].reshape(5, 93), x[601:631]
        ball = np.concatenate([bh[:15].reshape(5, 3), bh[15:30].reshape(5, 3)], -1)

        def nrm(v, k):
            return (v - p[f"{k}.mean"]) / (p[f"{k}.std"] + 1e-2)

        def lin(v, k):
            return v @ p[f"{k}.weight"].T + p[f"{k}.bias"]
        tok = lin(nrm(st, "state_norm"), "state_input") + p["student_position"].reshape(5, D_MODEL) + \
            lin(nrm(ball, "ball_norm"), "ball_input")
        hd = D_MODEL // HEADS
        for i in range(2):
            pre = f"encoder.layers.{i}."
            qkv = tok @ p[pre + "self_attn.in_proj_weight"].T + p[pre + "self_attn.in_proj_bias"]
            q, k, v = qkv[:, :D_MODEL], qkv[:, D_MODEL:2 * D_MODEL], qkv[:, 2 * D_MODEL:]
            outs = []
            for h in range(HEADS):
                sl = slice(h * hd, (h + 1) * hd)
                att = q[:, sl] @ k[:, sl].T / math.sqrt(hd)
                att = np.exp(att - att.max(-1, keepdims=True))
                att /= att.sum(-1, keepdims=True)
                outs.append(att @ v[:, sl])
            sa = np.concatenate(outs, -1) @ p[pre + "self_attn.out_proj.weight"].T + p[pre + "self_attn.out_proj.bias"]
            tok = _layer_norm(tok + sa, p[pre + "norm1.weight"], p[pre + "norm1.bias"])
            ff = lin(_gelu(lin(tok, pre + "linear1")), pre + "linear2")
            tok = _layer_norm(tok + ff, p[pre + "norm2.weight"], p[pre + "norm2.bias"])
        z = _layer_norm(tok[-1], p["intent_norm.weight"], p["intent_norm.bias"])
        h = np.concatenate([nrm(cur, "obs_norm"), z])
        for k in ("mlp.0", "mlp.2", "mlp.4"):
            h = _elu(lin(h, k))
        return lin(h, "mlp.6")


# ------------------------------------------------------------------------------------------------ the observation
def quat2mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _hist(buf, lags):
    vals = list(buf)
    n = len(vals) - 1
    return np.concatenate([vals[max(0, n - lag)] for lag in lags])


class Policy:
    """The ATHLETE 631-D student observation (their deploy builder, re-implemented) and the action map
    q_target = default + scale * action, with the rally network `rally` (a weights id)."""

    def __init__(self, rally: str, landing_startup=(5.0, 0.0)):
        self.net = Actor(rally)
        self.q0 = np.array(META["default_joint_pos"], float)
        self.scale = np.array(META["action_scale"], float)
        self.kp = np.array(META["joint_stiffness"], float)
        self.kd = np.array(META["joint_damping"], float)
        self.landing_startup = np.asarray(landing_startup, float)
        self.last_action = np.zeros(N)

    def reset(self, root_pos, root_quat):
        R = quat2mat(root_quat)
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

    def set_target_w(self, xy):
        self.target_w = np.array([xy[0], xy[1], 0.0])

    def obs(self, root_pos, root_quat, ang_vel_b, q, qd, ball_p, ball_v, sweet_p_w, sweet_relv_b, global_root):
        root_pos = np.asarray(root_pos, float)
        R = quat2mat(root_quat)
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
        cur = np.concatenate([ang, qrel, qd, a, land, _hist(self.bp_b, LAGS), _hist(self.bv_b, LAGS),
                              np.asarray(sweet_relv_b, float), g_b, Rt @ (np.asarray(sweet_p_w, float) - root_pos),
                              head, np.asarray(global_root, float)])
        sh = _hist(self.state_h, LAGS)
        P = _hist(self.bp_w, LAGS).reshape(5, 3)
        V = _hist(self.bv_w, LAGS).reshape(5, 3)
        ib = np.concatenate([((P - root_pos) @ R).reshape(-1), (V @ R).reshape(-1)])
        o = np.concatenate([cur, sh, ib]).astype(np.float32)
        assert o.shape == (631,)
        return o

    def act(self, o, net=None):
        a = (net or self.net)(o).astype(float)
        self.last_action = a
        return self.q0 + self.scale * a, a
