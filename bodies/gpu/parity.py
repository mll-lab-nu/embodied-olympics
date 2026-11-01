"""The parity test of the GPU training kit (mandatory for every sport that adopts the kit): the GPU twin
(bodies/gpu/twin.py, MuJoCo Warp, float32) against the CPU match world's execution of the same robot (MuJoCo C as
the match runs it, float64), for N seconds, in three trials:

  open      open loop, free root: both sides get the same rows (rest + small sines, 0.05 rad per joint); compared:
            the root's path and the joints over the first 2 s (before an unbalanced robot falls), strictly until the
            first landing (a robot-floor contact back after LANDING_GAP_S without it: a foot set down again)
  held      closed loop, root held in the air (LIFT_M above the stand height, the referee's hold all the time): each
            side runs the same outer controller on its own state (rows = q_ref(t) + K (q_ref(t) - q)) along a fixed
            reference trajectory; compared: the joints and the tracking error; this isolates the chain (PD,
            latency, motors) from contact chaos (feet on the floor make GPU runs differ from each other by up to
            0.02 rad: MuJoCo Warp is not bit-reproducible)
  closed    the same controller, free root (the robot may fall: single trajectories diverge after impacts, so this
            trial compares the first second strictly, until the first self-contact or landing, and reports the rest)

The strict trials run with the chain's joint sensing off on both sides: the twin draws its noise from torch's
generator and the CPU from numpy's, so the two sides would compare two noise samples, not two simulators (two seeds
of the same CPU chain differ by 0.02-0.05 rad within 2 s on a G1 standing on its legs). A chain with sensing gets a
fourth check on the twin alone, `sensing`: the twin's measured-minus-true joint angles and speeds (NOISE_WORLDS
worlds, NOISE_S of physics steps, at rest and at 2 rad/s) have the chain's standard deviations within NOISE_REL.

Contacts: one MuJoCo Warp step agrees with one MuJoCo C step to float32 rounding (about 1e-6 rad/s on the G1, with
the damping implicit or explicit) in free motion and in resting contact, but an impact (a foot set down, a hand
hitting the body) is resolved differently by the two contact solvers (1e-2 rad/s in one step), and the rows of
the open-loop trial set an unbalanced robot rocking on its feet within about a second. So each strict window ends
at the first impact the CPU side sees.

    from bodies.gpu import parity as P
    rep = P.run(model, chain, cpu="chain", seconds=4.0)        # needs the kit's Python (GPU twin) and a CPU Python
                                                               # with the match's MuJoCo (P.match_python())
    P.check(rep, P.TOLERANCES)                                 # [] = within tolerance, else the failures

cpu: "chain" (bodies/gpu/chain.py CpuChain: the same chain on MuJoCo C; its equality with the library's own
JointPD / Arbiter is a CPU unit test, bodies/gpu/tests/test_chain.py) or "module:factory" (a sport's own CPU robot
simulator: factory(model_path, chain) returns an object with reset(q, hold_root_s, lift) and step(row) -> state dict
with joint_pos and root_pos, e.g. soccer's robot_sim; lift: the root's height above the stand height). The CPU side
runs in a subprocess with the match's Python
(RO_MATCH_PYTHON, default python3), so the comparison is against the match's MuJoCo version.

Command line: python -m bodies.gpu.parity --model M.xml --chain C.json [--cpu chain] [--seconds 4] [--out rep.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRIALS = ("open", "held", "closed")
# Tolerances (calibrated on the Booster T1 / T2 and the G1 with racket, 2026-10-28; docs/gpu_training_kit.md):
# per trial, the largest deviation over the stated window
TOLERANCES = {
    "open": {"window_s": 2.0, "root_pos_m": 0.01, "joint_rad": 0.05},
    "held": {"window_s": 4.0, "joint_rad": 0.002, "track_rms_rel": 0.05},
    "closed": {"window_s": 1.0, "root_pos_m": 0.01, "joint_rad": 0.05},
}
REF_AMP = 0.15                      # the closed-loop reference: this fraction of each joint's range from rest
OPEN_AMP = 0.05                     # rad: the open-loop trial's sines
LIFT_M = 0.5                        # the held trial's root above the stand height (no floor contact)
K_OUTER = 0.5                       # the closed-loop trials' outer gain (row = q_ref + K (q_ref - q))
LANDING_GAP_S = 0.1                 # a robot-floor contact pair absent this long and back: a landing (an impact)
NOISE_WORLDS = 256                  # the sensing check: worlds, seconds, relative tolerance of the noise's std
NOISE_S = 0.5
NOISE_REL = 0.1


def match_python() -> str:
    return os.environ.get("RO_MATCH_PYTHON", "python3")


# ------------------------------------------------------------------------------------------------ the inputs
def reference(chain, k: int, amp: float = REF_AMP, absolute: float | None = None) -> np.ndarray:
    """The rows' reference at control step k: the rest pose plus a sum of two sines per commanded joint, at most amp
    of each joint's range from rest (or `absolute` rad), inside the range; the held joints at their hold targets."""
    rest = np.asarray(chain.rest_q if chain.rest_q is not None else np.zeros(chain.n), float)
    lo, hi = np.asarray(chain.lo), np.asarray(chain.hi)
    t = k * chain.control_dt
    i = np.arange(chain.n)
    s = 0.6 * np.sin(2 * math.pi * 0.7 * t + 0.9 * i) + 0.4 * np.sin(2 * math.pi * 1.9 * t + 2.3 * i)
    a = amp * np.minimum(hi - rest, rest - lo).clip(min=0.0) if absolute is None else np.full(chain.n, absolute)
    q = np.clip(rest + a * s, lo, hi)
    if chain.hold_q is not None:
        q = np.where(chain.agent, q, chain.hold_q)
    return q


def open_rows(chain, k: int) -> np.ndarray:
    return reference(chain, k, absolute=OPEN_AMP)


def outer(chain, k: int, q: np.ndarray) -> np.ndarray:
    r = reference(chain, k)
    return r + K_OUTER * (r - q)


# ------------------------------------------------------------------------------------------------ the CPU side
def run_cpu(model_path: str, chain_json: str, cpu: str, seconds: float, prefix: str | None = None) -> dict:
    """In the match's Python: the three trials on the CPU reference. Returns arrays per trial."""
    sys.path.insert(0, str(ROOT))
    import mujoco
    from bodies.gpu.chain import Chain, CpuChain
    chain = Chain.from_json(chain_json)
    if cpu == "chain":
        m = mujoco.MjModel.from_xml_path(model_path)
        make = lambda: CpuChain(m, chain, prefix=prefix)  # noqa: E731
    else:
        mod, fn = cpu.split(":")
        import importlib
        f = getattr(importlib.import_module(mod), fn)
        make = lambda: f(model_path, chain)  # noqa: E731
    steps = int(round(seconds / chain.control_dt))
    out = {"mujoco": mujoco.__version__}
    for trial in TRIALS:
        s = make()
        hold = seconds + 1.0 if trial == "held" else 0.0
        st = s.reset(q=chain.rest_q, hold_root_s=hold, lift=LIFT_M if trial == "held" else 0.0)
        J, P, C, F = [], [], [], []
        for k in range(steps):
            if trial == "open":
                row = open_rows(chain, k)
            else:
                row = outer(chain, k, np.asarray(st["joint_pos"], float))
            st = s.step(row)
            J.append(np.asarray(st["joint_pos"], float))
            P.append(np.asarray(st.get("root_pos", np.zeros(3)), float))
            C.append(self_contact(getattr(s, "m", None), getattr(s, "d", None)))
            F.append(floor_pairs(getattr(s, "m", None), getattr(s, "d", None)))
        out[trial] = {"joint_pos": np.array(J).tolist(), "root_pos": np.array(P).tolist(), "self_contact": C,
                      "landing": landings(F, max(1, int(round(LANDING_GAP_S / chain.control_dt))))}
    return out


def self_contact(m, d) -> bool:
    """Whether two geoms of bodies other than the world touch (the robot touching itself or a carried object; the
    floor and other world geoms excluded): impacts make single trajectories diverge, so the strict comparison of the
    held and closed trials ends at the first one."""
    if m is None or d is None:
        return False
    for i in range(d.ncon):
        c = d.contact[i]
        if m.geom_bodyid[c.geom1] != 0 and m.geom_bodyid[c.geom2] != 0:
            return True
    return False


def floor_pairs(m, d) -> set | None:
    """The (robot geom, world geom) pairs in contact (the world: geoms of body 0, the floor), None without a model."""
    if m is None or d is None:
        return None
    out = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if (b1 == 0) != (b2 == 0):
            out.add((int(c.geom1), int(c.geom2)))
    return out


def landings(pairs: list, gap: int) -> list:
    """Per control step: a robot-floor pair in contact that was in contact in none of the `gap` steps before (a foot
    set down again: an impact); never in the first `gap` steps (the robot settling on the floor)."""
    out = []
    for k, p in enumerate(pairs):
        if p is None or k < gap:
            out.append(False)
            continue
        seen = set().union(*[q for q in pairs[k - gap:k] if q is not None])
        out.append(bool(p - seen))
    return out


def strict_chain(chain):
    """The chain of the strict trials: joint sensing off (module docstring)."""
    from .chain import Chain
    c = Chain.from_json(chain.to_json())
    c.sensing = None
    return c


def _cpu_subprocess(model_path, chain_json, cpu, seconds, prefix) -> dict:
    with tempfile.TemporaryDirectory() as td:
        cj = Path(td) / "chain.json"
        cj.write_text(chain_json)
        out = Path(td) / "cpu.json"
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT)] + [p for p in os.environ.get("PYTHONPATH",
                                                                                                    "").split(os.pathsep) if p])}
        subprocess.run([match_python(), "-m", "bodies.gpu.parity", "--cpu-side", "--model", str(model_path),
                        "--chain", str(cj), "--cpu", cpu, "--seconds", str(seconds)] + ([] if prefix is None else [
                        "--prefix", prefix]) + [
                        "--out", str(out)], check=True, env=env, cwd=str(ROOT))
        return json.loads(out.read_text())


# ------------------------------------------------------------------------------------------------ the GPU side
def run_gpu(model_path, chain, seconds: float, device: str = "cuda:0", prefix: str | None = None,
            num_envs: int = 2) -> dict:
    from . import _imports  # noqa: F401
    import mujoco
    import torch
    from .twin import GpuTwin
    tw = GpuTwin(model_path, chain, num_envs=num_envs, device=device, prefix=prefix)
    steps = int(round(seconds / chain.control_dt))
    out = {"mujoco": mujoco.__version__, "info": tw.info()}
    for trial in TRIALS:
        hold = seconds + 1.0 if trial == "held" else 0.0
        z = (chain.base_z or 0.0) + (LIFT_M if trial == "held" else 0.0)
        st = tw.reset(q=torch.as_tensor(chain.rest_q, dtype=torch.float32), hold_root_s=hold,
                      pos=torch.tensor([0.0, 0.0, z]) if chain.base_z is not None else None)
        J, P = [], []
        for k in range(steps):
            if trial == "open":
                row = torch.as_tensor(open_rows(chain, k), dtype=torch.float32, device=tw.dev).expand(num_envs, -1)
            else:
                q = st["joint_pos"][0].double().cpu().numpy()
                row = torch.as_tensor(outer(chain, k, q), dtype=torch.float32, device=tw.dev).expand(num_envs, -1)
            st = tw.step(row)
            J.append(st["joint_pos"][0].double().cpu().numpy())
            P.append(st["root_pos"][0].double().cpu().numpy() if "root_pos" in st else np.zeros(3))
        out[trial] = {"joint_pos": np.array(J).tolist(), "root_pos": np.array(P).tolist()}
    return out


def run_sensing(model_path, chain, device: str = "cuda:0", prefix: str | None = None) -> dict | None:
    """The twin's joint sensing against the chain's model (module docstring): NOISE_WORLDS worlds x NOISE_S of
    physics steps of the twin's sensing (GpuTwin._measure) at the rest pose, at rest and at 2 rad/s; per joint the std
    of measured - true angle (the model: q_std + q_std_v |qd|, the encoder's quantum adding quantum^2 / 12 in
    variance) and speed (qd_std), as ratios measured / model. None without sensing."""
    if chain.sensing is None:
        return None
    from . import _imports  # noqa: F401
    import torch
    from .twin import GpuTwin
    tw = GpuTwin(model_path, chain, num_envs=NOISE_WORLDS, device=device, prefix=prefix, seed=1, graph=False)
    s = chain.sensing
    n = int(round(NOISE_S / chain.physics_dt))
    rq, rv, bq, bv = [], [], 0.0, 0.0
    for speed in (0.0, 2.0):
        rest = chain.rest_q if chain.rest_q is not None else np.zeros(chain.n)
        q = torch.as_tensor(np.asarray(rest, float), dtype=torch.float32, device=tw.dev).expand(tw.n_envs, -1).contiguous()
        qd = torch.full_like(q, speed)
        dq, dv = [], []
        for _ in range(n):
            qm, qdm = tw._measure(q, qd)
            dq.append((qm - q).double().cpu().numpy())
            dv.append((qdm - qd).double().cpu().numpy())
        dq, dv = np.concatenate(dq), np.concatenate(dv)
        mq = np.sqrt((np.asarray(s["q_std"]) + np.asarray(s["q_std_v"]) * speed) ** 2 + np.asarray(s["quantum"]) ** 2 / 12)
        mv = np.asarray(s["qd_std"], float)
        rq.append(np.where(mq > 0, dq.std(0) / np.where(mq > 0, mq, 1.0), 1.0))
        rv.append(np.where(mv > 0, dv.std(0) / np.where(mv > 0, mv, 1.0), 1.0))
        bq = max(bq, float(np.abs(dq.mean(0)).max()))
        bv = max(bv, float(np.abs(dv.mean(0)).max()))
    rq, rv = np.concatenate(rq), np.concatenate(rv)
    return {"samples_per_joint": int(2 * n * tw.n_envs), "q_std_ratio": [float(rq.min()), float(rq.max())],
            "qd_std_ratio": [float(rv.min()), float(rv.max())], "q_bias_max_rad": bq, "qd_bias_max_rad_s": bv}


# ------------------------------------------------------------------------------------------------ comparing
def compare(cpu: dict, gpu: dict, chain, seconds: float) -> dict:
    per_s = int(round(1.0 / chain.control_dt))
    rep = {"seconds": seconds, "control_dt": chain.control_dt, "cpu_mujoco": cpu.get("mujoco"),
           "gpu_mujoco": gpu.get("mujoco"), "trials": {}}
    ag = np.asarray(chain.agent, bool)
    for trial in TRIALS:
        Jc, Jg = np.array(cpu[trial]["joint_pos"]), np.array(gpu[trial]["joint_pos"])
        Pc, Pg = np.array(cpu[trial]["root_pos"]), np.array(gpu[trial]["root_pos"])
        dj = np.abs(Jc - Jg)[:, ag].max(1)
        dp = np.linalg.norm(Pc - Pg, axis=1)
        ref = np.array([(open_rows if trial == "open" else reference)(chain, k) for k in range(len(Jc))])[:, ag]
        tc = np.sqrt(((Jc[:, ag] - ref) ** 2).mean(1))
        tg = np.sqrt(((Jg[:, ag] - ref) ** 2).mean(1))
        by = lambda x: [float(x[i:i + per_s].max()) for i in range(0, len(x), per_s)]  # noqa: E731
        sc = list(cpu[trial].get("self_contact") or [])
        first = next((k for k, v in enumerate(sc) if v), None)
        land = next((k for k, v in enumerate(cpu[trial].get("landing") or []) if v), None)
        ends = [k for k in ((None if trial == "open" else first), land) if k is not None]
        cut = len(dj) if not ends else max(min(ends), 1)
        rep["trials"][trial] = {
            "first_self_contact_s": None if first is None else round((first + 1) * chain.control_dt, 3),
            "first_landing_s": None if land is None else round((land + 1) * chain.control_dt, 3),
            "strict_until_s": round(cut * chain.control_dt, 3),
            "joint_rad_max_strict": float(dj[:cut].max()), "root_pos_m_max_strict": float(dp[:cut].max()),
            "joint_rad_max_by_second": by(dj), "root_pos_m_max_by_second": by(dp),
            "track_rms_cpu": float(tc.mean()), "track_rms_gpu": float(tg.mean()),
            "root_drop_cpu_m": float(Pc[0, 2] - Pc[:, 2].min()) if len(Pc) else 0.0,
            "root_drop_gpu_m": float(Pg[0, 2] - Pg[:, 2].min()) if len(Pg) else 0.0}
    return rep


def check(rep: dict, tol: dict | None = None) -> list[str]:
    """The trials' deviations against the tolerances: [] = parity holds, else one line per failure."""
    tol = tol or TOLERANCES
    bad = []
    sn = rep.get("sensing")
    if sn:
        for f in ("q_std_ratio", "qd_std_ratio"):
            lo, hi = sn[f]
            if lo < 1.0 - NOISE_REL or hi > 1.0 + NOISE_REL:
                bad.append(f"sensing: {f} {lo:.3f}-{hi:.3f} (tolerance 1 +- {NOISE_REL})")
    for trial, T in tol.items():
        r = rep["trials"].get(trial)
        if r is None:
            bad.append(f"{trial}: not run")
            continue
        w = max(1, int(round(T["window_s"])))
        until = min(T["window_s"], r.get("strict_until_s", T["window_s"]))
        jv = r["joint_rad_max_strict"] if until < T["window_s"] else max(r["joint_rad_max_by_second"][:w])
        pv = r["root_pos_m_max_strict"] if until < T["window_s"] else max(r["root_pos_m_max_by_second"][:w])
        if "joint_rad" in T and jv > T["joint_rad"]:
            bad.append(f"{trial}: joints differ by {jv:.4f} rad within {until} s (tolerance {T['joint_rad']})")
        if "root_pos_m" in T and pv > T["root_pos_m"]:
            bad.append(f"{trial}: the root differs by {pv:.4f} m within {until} s (tolerance {T['root_pos_m']})")
        if "track_rms_rel" in T:
            a, b = r["track_rms_cpu"], r["track_rms_gpu"]
            if abs(a - b) > T["track_rms_rel"] * max(a, 1e-3):
                bad.append(f"{trial}: tracking error CPU {a:.4f} vs GPU {b:.4f} rad (tolerance "
                           f"{T['track_rms_rel']:.0%})")
    return bad


def run(model_path, chain, cpu: str = "chain", seconds: float = 4.0, device: str = "cuda:0",
        prefix: str | None = None) -> dict:
    """Both sides and the comparison (the GPU side in this process: the kit's Python)."""
    from .chain import Chain
    if not isinstance(chain, Chain):
        chain = Chain.from_json(chain)
    sc = strict_chain(chain)
    c = _cpu_subprocess(model_path, sc.to_json(), cpu, seconds, prefix)
    g = run_gpu(model_path, sc, seconds, device, prefix)
    rep = compare(c, g, sc, seconds)
    rep.update(body=chain.body, revision=chain.revision, cpu=cpu, model=str(model_path), gpu_info=g.get("info"),
               sensing=run_sensing(model_path, chain, device, prefix))
    rep["failures"] = check(rep)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--chain", required=True)
    ap.add_argument("--cpu", default="chain")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out")
    ap.add_argument("--cpu-side", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.cpu_side:
        res = run_cpu(a.model, Path(a.chain).read_text(), a.cpu, a.seconds, a.prefix)
        Path(a.out).write_text(json.dumps(res))
        return 0
    rep = run(a.model, Path(a.chain).read_text(), a.cpu, a.seconds, a.device, a.prefix)
    s = json.dumps(rep, indent=1)
    if a.out:
        Path(a.out).write_text(s)
    print(s)
    return 1 if rep["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
