"""The robot library's body-realism rule (bodies/README.md §3.1 "realism"): what a library body models, and from where.

The rule has three layers and a list of what is left out: A the body (what the robot is and how far it can move), B
execution (how a command becomes motion), C objects and contact (whether the ball, the equipment and their contacts
behave like real ones). A follows what nearly every sim-to-real humanoid framework models, B adds what is common and
changes sports outcomes, C is the sport-side evidence that decides who wins a ball game. Each body declares its part
in body.toml [realism] (sources there say which vendor file each item comes from); `problems(decl)` checks the
declaration and `tools/ci/check-robot-limits.py` (L6) runs it for every robot.

  A  every body   the official URDF / MJCF (kinematics, masses, inertias); joint position ranges; the vendor's torque
                  limits; the vendor's armature (rotor inertia x gear ratio^2); the vendor's joint speed limits; the
                  platform's PD law (tau = kp (q* - q) + kd (qd* - qd) + tau_ff) at the vendor's control rate with the
                  platform's default gains; self-collision (body.toml [self_collision])
  B  common       an action latency per the vendor's own code (body.toml [realism] action_latency_ms with its source
                  action_latency: Booster 20 ms, booster_train trains with 10-40 ms; Unitree 0, unitree_rl_lab and
                  unitree_rl_gym apply none); a property of the body that its PD applies, bodies/vendor_body.py; the
                  sport-level reaction delay D is gone since core 0.5.0, an act takes effect at e = r + L; a motor torque-speed curve only where the
                  vendor publishes one ([motors]: Unitree for the G1, booster_train for the Booster T1 / T2); a body
                  without a vendor curve is limited by its torque limit and speed limit only (no estimated curve);
                  where the body's real low-level command accepts gains and torques (body.toml [lowlevel] interface:
                  Unitree's LowCmd, Booster's LowCmd), the Engineer track may send any non-negative kp / kd per joint
                  and a feed-forward torque, as the real command takes them (#417 option 4'); without gains the PD
                  runs at the vendor's real deployment gains ([walk], [lowlevel.default], [controller]); every torque,
                  feed-forward included, goes through the vendor curves and torque limits, so no gain gives more torque
                  than the motor has; the PD's damping is integrated implicitly as Isaac Lab and mjlab do ([controller]
                  pd_damping, bodies/servo.py), stable for any kd; the only gain bound is the simulator's numerical-
                  stability bound on kp (body.toml [lowlevel.stability], bodies/gainbound.py: the explicit stiffness at
                  the physics step h, kp < 4 I / h^2), not a realism value, a kp above it clipped and reported; joint sensing at
                  the real robot's level (body.toml [sensing], bodies/sensing.py: encoder quantisation, velocity-
                  estimate noise), seen by the PD and the seat alike, seeded, the same for both sides (issue #416)
  C  objects and  (1) general calibration, every sport: the ball, the equipment, the field surface and the contacts
     contact      between objects calibrated to real measurements, each with a source; (2) seeded execution error, per
                  sport, where real robots scatter: declared by the sport (sport.toml), not by the body
  left out        motor heating (I^2 t foldback), bus power caps, torque-rate limits and joint acceleration / jerk
                  limits on legged bodies, back-EMF braking, our own estimated motor curves
  kept            what a vendor's controller really does on an arm (libfranka's velocity / acceleration / jerk / torque
                  rate limits and its reflexes; KUKA's), and vendor locomotion APIs (the walking command's range and
                  rate, servo.WalkCommand)

Open (not decided by the rule): whether a seeded execution error (C (2)) becomes a rule for every sport; which Booster
T1 torque limit is authoritative (booster_train / the 23-DoF URDF: hip pitch 98.8, knee 130.5 N m; booster_gym's URDF
and the Booster Lab paper: 45 / 60).

Stdlib only at import (the CI check imports it); numpy / mujoco only inside the helpers that need them.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

LAYER_NAMES = {"A": "body", "B": "execution", "C": "objects and contact"}
LAYERS = {
    "A": ("official model", "joint ranges", "vendor torque limits", "vendor armature", "vendor joint speed limits",
          "the platform's PD law and default gains at the vendor's control rate", "self-collision"),
    "B": ("action latency per the vendor's code (Booster 20 ms; Unitree 0)", "vendor torque-speed curves only",
          "agent gains (any non-negative kp / kd, the vendor's deployment gains by default) + feed-forward, only where "
          "the real low-level command takes them; torque always through the vendor curves and limits; a simulator "
          "stability bound only (not realism)",
          "real-level joint sensing (encoder quantisation, velocity noise), seeded, both sides alike"),
    "C": ("(1) general calibration: ball, equipment, surface and object-object contact to real values (sport.toml)",
          "(2) seeded execution error where real robots scatter (sport.toml)"),
}
LEFT_OUT = ("motor heating (I^2 t)", "bus power cap", "torque-rate limits on legged bodies",
            "joint acceleration / jerk limits on legged bodies", "back-EMF braking", "estimated motor curves")
SOURCE_RE = re.compile(r"^(S\d+\b|NONE\b|MODEL\b)")
# Entries kept byte-identical for a world that has not switched to the rule yet: name -> (why, the entry that follows
# the rule). Not checked by problems(); remove the entry (and its old parts: servo.Actuators' thermal / power stages)
# when its last world has switched.
LEGACY = {
    "booster_t1": ("the soccer worlds' lower-body-only T1 (sports/soccer, sports/soccer_hsl: the sai-mujoco lower body, "
                   "booster_gym's 45 / 60 N m URDF, an estimated motor curve, I^2 t heating, a 1 kW bus cap); the "
                   "soccer world switches to the full T1 in a revision of its own", "booster_t1_23dof"),
}
REQUIRED_KEYS = ("profile", "armature", "motor_curves", "action_latency_ms", "action_latency")
INTERFACES = ("position", "gains+torque")      # [lowlevel] interface: what the real low-level command takes per motor


def problems(decl: dict) -> list[str]:
    """What a body.toml declares against the rule. Every robot with joints a sport drives as a legged / humanoid body
    (kind legs, legged, model) has [realism]: profile "A+B", the armature's source (S<k>: a vendor file, or "MODEL:
    <why>" when the vendor publishes none and the official model's value stands), the motor curves' source (S<k>, or
    "NONE: <why>": torque and speed limits only), action_latency_ms (>= 0; 0 allowed) with its source action_latency
    (S<k>: the vendor's training / deployment code). Nothing of LEFT_OUT: no [motors.thermal] or
    [motors.bus], no torque-rate / acceleration / jerk value on a legged group, no [motors] curve without a vendor
    source. A body in LEGACY (kept unchanged for a world that has not switched yet) is not checked."""
    out = []
    b = decl.get("body") or {}
    kind = b.get("kind")
    R = decl.get("realism")
    mot = decl.get("motors") or {}
    if kind not in ("legs", "legged", "model"):
        return out                                   # the arms keep their vendor controllers' limits (rule: kept)
    if b.get("name") in LEGACY:                      # kept unchanged for a world that has not switched yet
        return out
    if not isinstance(R, dict):
        return [f"{b.get('name')}: no [realism] (bodies/realism.py)"]
    for k in REQUIRED_KEYS:
        if k not in R:
            out.append(f"[realism] {k} missing")
    if R.get("profile") not in ("A+B",):
        out.append(f"[realism] profile {R.get('profile')!r}: the library's rule is 'A+B' (C is the sport's)")
    for k in ("armature", "motor_curves", "action_latency"):
        s = str(R.get(k, ""))
        if not SOURCE_RE.match(s):
            out.append(f"[realism] {k}: source {s!r} is not S<k>, NONE: <why> or MODEL: <why>")
        for ref in re.findall(r"\bS\d+\b", s):
            if ref not in (decl.get("sources") or {}):
                out.append(f"[realism] {k}: {ref} is not in [sources]")
    if "action_latency" in R and not re.match(r"^S\d+\b", str(R["action_latency"])):
        out.append("[realism] action_latency: the latency's source must be the vendor's code (S<k>), 0 included")
    curves = {k: v for k, v in mot.items() if isinstance(v, dict) and "X1" in v}
    if curves and str(R.get("motor_curves", "")).startswith("NONE"):
        out.append("[realism] motor_curves says NONE but [motors] declares curves")
    if not curves and str(R.get("motor_curves", "")).startswith("S"):
        out.append("[realism] motor_curves names a source but [motors] declares no curve")
    left = []
    if "thermal" in mot:
        left.append("[motors.thermal] (heating)")
    if "bus" in mot:
        left.append("[motors.bus] (bus power)")
    for g, L in (decl.get("limits") or {}).items():
        if isinstance(L, dict) and g in ("leg", "legs", "waist", "arm", "head"):
            for q in ("torque_rate_nm_s", "accel_rad_s2", "jerk_rad_s3"):
                if q in L:
                    left.append(f"[limits.{g}] {q}")
    if left:
        out += [f"{x}: left out by the rule (bodies/realism.py LEFT_OUT)" for x in left]
    out += _lowlevel_problems(decl)
    out += _sensing_problems(decl)
    try:
        lat = float(R.get("action_latency_ms", "nan"))
        if not lat >= 0:
            out.append("[realism] action_latency_ms must be >= 0")
    except (TypeError, ValueError):
        out.append("[realism] action_latency_ms must be a number")
    return out


def _sourced(decl: dict, text, what: str) -> list[str]:
    s = str(text or "")
    if not re.match(r"^S\d+\b", s):
        return [f"{what}: source {s!r} does not start with S<k>"]
    return [f"{what}: {ref} is not in [sources]" for ref in re.findall(r"\bS\d+\b", s)
            if ref not in (decl.get("sources") or {})]


def _lowlevel_problems(decl: dict) -> list[str]:
    """[lowlevel] (B): interface says what the real low-level command takes ("position", or "gains+torque" with a
    source). No gain caps (#417 option 4': the real command takes any gain); a "gains+torque" body declares the
    simulator's numerical-stability bound, [lowlevel.stability] inertia_kg_m2 for every [motors.assign] key (source
    "DERIVED: bodies/gainbound.py ..."; no kp_floor / kd_floor: the PD's damping is implicit, [controller]
    pd_damping), and [lowlevel.default] (the gains without a command's own), when it has one, with its source
    (S<k>)."""
    LL = decl.get("lowlevel")
    if not isinstance(LL, dict):
        return []
    out = []
    iface = LL.get("interface")
    src = LL.get("source") or {}
    if iface not in INTERFACES:
        return [f"[lowlevel] interface {iface!r}: one of {INTERFACES} (what the real low-level command takes)"]
    out += _sourced(decl, src.get("interface"), "[lowlevel.source] interface")
    for k in ("kp_max", "kd_max"):
        if k in LL:
            out.append(f"[lowlevel] {k}: no gain caps (#417 option 4'); the simulator's bound is [lowlevel.stability]")
    S = LL.get("stability")
    if iface == "gains+torque":
        I = (S or {}).get("inertia_kg_m2") if isinstance(S, dict) else None
        keys = list(((decl.get("motors") or {}).get("assign") or {}))
        if not isinstance(I, dict):
            out.append("[lowlevel.stability] inertia_kg_m2 missing (the simulator's gain bound, bodies/gainbound.py)")
        else:
            miss = [k for k in keys if k not in I]
            if miss:
                out.append(f"[lowlevel.stability] inertia_kg_m2 has no {miss}")
            bad = [k for k, v in I.items() if not (isinstance(v, (int, float)) and v > 0)]
            if bad:
                out.append(f"[lowlevel.stability] inertia_kg_m2 not > 0: {bad}")
        if not str(src.get("stability", "")).startswith("DERIVED"):
            out.append("[lowlevel.source] stability: 'DERIVED (bodies/gainbound.py ...)' (a numerical bound, not a "
                       "real-robot value)")
    elif S is not None:
        out.append("[lowlevel.stability] on a body whose real low-level command takes no gains")
    if isinstance(S, dict) and ("kp_floor" in S or "kd_floor" in S):
        out.append("[lowlevel.stability] kp_floor / kd_floor: gone (the PD's damping is implicit, [controller] "
                   "pd_damping; the bound binds no documented gain)")
    if "default" in LL:
        out += _sourced(decl, src.get("default"), "[lowlevel.source] default")
    return out


def _sensing_problems(decl: dict) -> list[str]:
    """[sensing] (B): the joint sensing model's numbers (bodies/sensing.py), each with a source."""
    S = decl.get("sensing")
    if not isinstance(S, dict):
        return ["no [sensing] (B: real-level joint sensing, bodies/sensing.py)"]
    out = []
    src = S.get("source") or {}
    for k in ("encoder_bits", "q_noise_std_rad", "qd_noise_std_rad_s"):
        if k not in S:
            out.append(f"[sensing] {k} missing")
        out += _sourced(decl, src.get(k), f"[sensing.source] {k}")
    for k in ("encoder_ratio", "q_noise_per_speed_s"):
        if k in S:
            out += _sourced(decl, src.get(k), f"[sensing.source] {k}")
    return out


def motor_of(decl: dict, key: str) -> dict | None:
    """A joint's motor (body.toml [motors] entry) by its [motors.assign] key, or None."""
    mot = decl.get("motors") or {}
    name = (mot.get("assign") or {}).get(key)
    return mot.get(name) if name else None


def armature_of(decl: dict, key: str) -> float | None:
    """A joint's armature (kg m^2, the motor's rotor inertia x gear ratio^2) from its motor's `armature`, or None."""
    m = motor_of(decl, key)
    return None if m is None or "armature" not in m else float(m["armature"])


def set_armature(root: ET.Element, decl: dict, key_of) -> int:
    """Write the vendor armature into an MJCF tree's joints: every <joint> whose name key_of(name) maps to a motor with
    an `armature` gets armature="<value>" (the joint's own attribute, so a default class cannot override it).
    key_of(joint name) -> the [motors.assign] key or None. Returns the number of joints set."""
    n = 0
    for j in root.iter("joint"):
        nm = j.get("name")
        k = key_of(nm) if nm else None
        a = armature_of(decl, k) if k else None
        if a is not None:
            j.set("armature", repr(a))
            n += 1
    return n


def pd_gains(armature, natural_freq_hz: float, damping_ratio: float):
    """The vendor's PD from the armature (booster_train, BeyondMimic): kp = J w^2, kd = 2 zeta J w, w = 2 pi f."""
    import numpy as np
    J = np.asarray(armature, float)
    w = 2.0 * np.pi * float(natural_freq_hz)
    return J * w * w, 2.0 * float(damping_ratio) * J * w


def action_latency_s(decl: dict) -> float:
    """The body's action latency (s): [realism] action_latency_ms, applied by the body's PD (vendor_body.JointPD)."""
    return float((decl.get("realism") or {}).get("action_latency_ms", 0.0)) / 1000.0


def table(decl: dict) -> dict:
    """The [realism] declaration as a /spec-ready dict (layers, what this body declares, the sources)."""
    R = dict(decl.get("realism") or {})
    return {"rule": "A+B (body) + C (sport)", "layers": {k: list(v) for k, v in LAYERS.items()},
            "layer_names": dict(LAYER_NAMES),
            "left_out": list(LEFT_OUT), "declared": R}
