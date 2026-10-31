"""Joint sensing at the real robot's level (the body-realism rule, layer B; issue #416): what the joint encoders and the
motor driver's velocity estimate report, as opposed to the simulator's exact state. An ideal simulator makes high PD
gains look free (no quantisation, no velocity noise); with this model the PD loop and the seat's observations both see
the measured state, so high gains cost in simulation what they cost on hardware (chatter, noise amplified by kp / kd).

    from bodies import sensing as SN
    sens = SN.JointSensing(decl, keys, seed, stream=0)   # decl: body.toml; keys: the joints' [motors.assign] keys
    q_m, qd_m = sens.measure(q, qd)                      # one sample (each PD step); also kept as sens.last
    sens.last                                            # the latest sample: what an observation shows (no new draw)
    SN.spec(decl)                                        # the model's numbers for a sport's /spec

The model (body.toml [sensing]; every number with its source in [sensing.source]):
  position  the joint-side encoder quantum: q_m = quantum * round(q / quantum), quantum = 2 pi / 2^bits / ratio, where
            ratio is the gear ratio between the encoder and the joint (1 for an output-side encoder), applied to the
            position plus a Gaussian noise of std q_noise_std_rad + q_noise_per_speed_s * |qd| (the shape of the
            bench-measured noise of Unitree's quasi-direct-drive motors; both default 0)
  velocity  the driver's velocity estimate: qd_m = qd + N(0, qd_noise_std_rad_s^2) per joint and sample
A joint key may override any of these ([sensing.joint.<key>]); the rest take the body's values.

Deterministic per seed: the stream is numpy's PCG64 from SeedSequence([seed, stream, SALT]). Parity: a sport gives the
two sides' corresponding robots the same seed and the same stream number (a role index, never the side), so both see
the same noise sequence; the draws do not depend on the state, so the sequences stay identical even when the two
robots' states differ. One Gaussian vector per measure() call: a sport calls it once per PD step for each robot, in
a fixed order. Observing never draws (sens.last), so an observation stays pure.
"""
from __future__ import annotations

import math

import numpy as np

SALT = 0x5E45
FIELDS = ("encoder_bits", "encoder_ratio", "q_noise_std_rad", "q_noise_per_speed_s", "qd_noise_std_rad_s")


def params(decl: dict, keys) -> dict:
    """Per joint (in the order of keys) the model's numbers: quantum (rad, 0 = none), q_std (rad), q_std_v (s: the
    position noise's growth with |qd|), qd_std (rad/s)."""
    S = decl.get("sensing")
    if not isinstance(S, dict):
        raise ValueError(f"{(decl.get('body') or {}).get('name')}: no [sensing] in body.toml (bodies/sensing.py)")
    J = S.get("joint") or {}
    out = {"quantum": [], "q_std": [], "q_std_v": [], "qd_std": []}
    for k in keys:
        v = {f: S.get(f) for f in FIELDS}
        v.update({f: x for f, x in (J.get(k) or {}).items() if f in FIELDS})
        bits, ratio = v["encoder_bits"], v["encoder_ratio"] or 1.0
        out["quantum"].append(0.0 if not bits else 2.0 * math.pi / (2.0 ** float(bits)) / float(ratio))
        out["q_std"].append(float(v["q_noise_std_rad"] or 0.0))
        out["q_std_v"].append(float(v["q_noise_per_speed_s"] or 0.0))
        out["qd_std"].append(float(v["qd_noise_std_rad_s"] or 0.0))
    return {k: np.asarray(x, float) for k, x in out.items()}


class JointSensing:
    """A body's joint sensors (module docstring). measure(q, qd) -> (q_m, qd_m); last: the latest sample."""

    def __init__(self, decl: dict, keys, seed: int = 0, stream: int = 0):
        P = params(decl, keys)
        self.quantum, self.q_std, self.q_std_v, self.qd_std = P["quantum"], P["q_std"], P["q_std_v"], P["qd_std"]
        self.n = len(self.quantum)
        self.seed, self.stream = int(seed), int(stream)
        self.reset()

    def reset(self):
        """Back to the start of the seed's stream (a new match / episode)."""
        self.rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, self.stream, SALT])))
        self.last = None
        self.samples = 0

    def clear(self):
        """Forget the latest sample (the robot was placed anew); the stream goes on (no rewind)."""
        self.last = None

    def measure(self, q, qd):
        q = np.asarray(q, float)
        qd = np.asarray(qd, float)
        z = self.rng.standard_normal(2 * self.n)          # always 2n draws: the stream does not depend on the state
        qm = q + (self.q_std + self.q_std_v * np.abs(qd)) * z[:self.n]
        qm = np.where(self.quantum > 0, np.round(qm / np.where(self.quantum > 0, self.quantum, 1.0)) * self.quantum, qm)
        qdm = qd + self.qd_std * z[self.n:]
        self.last = (qm, qdm)
        self.samples += 1
        return qm, qdm

    def memory(self):
        """For a state hash: the samples drawn (the stream's position) and the latest sample."""
        if self.last is None:
            return np.array([self.samples], float)
        return np.r_[self.samples, self.last[0], self.last[1]]


def make(decl: dict, keys, sensing):
    """A sport's `sensing` argument -> a JointSensing or None: None / False / "off" = exact state (no model); an int =
    the seed (stream 0); a (seed, stream) pair; a JointSensing as it is."""
    if sensing is None or sensing is False or sensing == "off":
        return None
    if isinstance(sensing, JointSensing):
        return sensing
    if isinstance(sensing, (tuple, list)):
        return JointSensing(decl, keys, int(sensing[0]), int(sensing[1]))
    if isinstance(sensing, bool):                      # True: seed 0
        return JointSensing(decl, keys, 0, 0)
    return JointSensing(decl, keys, int(sensing), 0)


def spec(decl: dict) -> dict:
    """The [sensing] declaration for a sport's /spec (JSON-able)."""
    S = dict(decl.get("sensing") or {})
    return {"model": "q: + Gaussian noise of std q_noise_std_rad + q_noise_per_speed_s |qd|, then the encoder quantum "
                     "2 pi / 2^bits / ratio; qd: + Gaussian noise of std qd_noise_std_rad_s; the PD and the observations "
                     "see the same sample", **{k: v for k, v in S.items()}}
