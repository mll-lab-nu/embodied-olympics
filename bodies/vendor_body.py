"""A full vendor model entry of the robot library (bodies/__init__.py MODELS): the vendor's official MJCF, every joint
with the vendor's limits, armature and torque-speed curves (body.toml), self-collision, and the platform's PD at the
vendor's control rate with the body's default action latency (the body-realism rule A + B, bodies/realism.py): the
platform's default gains; a sport may let the agent send its own gains (any non-negative kp / kd, clipped only at the
simulator's numerical-stability bound, bodies/gainbound.py) and a feed-forward torque where the real low-level command
takes them ([lowlevel]), and the joint sensing model ([sensing], bodies/sensing.py).

No rig, servo layout or walking policy yet: an entry to train on (the next step), not one a sport drives. What it gives:

    B = vendor_body.load(HERE)                       # bodies/<name>/body.py: load() returns this
    info = B.mount(scene, "A_", pos, yaw)            # the robot in a scene's MJCF tree (prefix, pose; self-collision
                                                     # pairs, one torque motor per joint at the vendor's torque limit)
    xml = B.robot_only_xml()                         # the robot alone on a floor (training, checks)
    pd = B.pd(model, "A_", physics_dt, sensing=seed) # the platform's PD: targets -> torques through servo.Actuators,
                                                     # on the measured joint state (bodies/sensing.py; None: exact)
    pd.reset(q); pd.write(d, q_target)               # every physics step; targets take effect after the latency
    pd.measured(d)                                   # the joint state the sensors reported at the latest step

Deterministic: float64 numpy; the only randomness is the joint sensing's seeded stream (bodies/sensing.py).
tools/make_model.py of each entry writes model.xml from the vendor's file (`make_model` below).
"""
from __future__ import annotations

import math
import shutil
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import realism as RL
from . import selfcollision as SC
from . import servo as SV

NAME_ATTRS = ("name", "joint", "body", "body1", "body2", "geom", "geom1", "geom2", "site", "mesh", "material",
              "class", "childclass", "target", "texture", "tendon", "actuator")


def short(j: str) -> str:
    """'left_hip_pitch_joint' -> 'hip_pitch', 'waist_yaw_joint' -> 'waist_yaw' (body.toml [motors.assign] keys)."""
    s = j[:-len("_joint")] if j.endswith("_joint") else j
    for side in ("left_", "right_"):
        if s.startswith(side):
            return s[len(side):]
    return s


def _fmt(v):
    return " ".join(repr(float(x)) for x in v)


class VendorBody:
    kind = "model"

    def __init__(self, here: Path):
        self.here = Path(here)
        self.decl = tomllib.loads((self.here / "body.toml").read_text())
        self.name = self.decl["body"]["name"]
        self.revision = self.decl["body"]["revision"]
        root = ET.parse(self.here / self.decl["body"]["model"]).getroot()
        self.joint_names = [j.get("name") for j in root.iter("joint") if j.get("type", "hinge") == "hinge"]
        self.keys = [short(j) for j in self.joint_names]
        M = self.decl["motors"]
        missing = [k for k in self.keys if k not in M["assign"]]
        if missing:
            raise ValueError(f"{self.name}: joints without a motor in [motors.assign]: {missing}")
        self.motor = {k: M[M["assign"][k]] for k in set(self.keys)}
        self.tau_max = np.array([float(self.motor[k]["Y1"]) for k in self.keys])
        self.armature = np.array([float(self.motor[k]["armature"]) for k in self.keys])
        C = self.decl["controller"]
        self.physics_dt, self.policy_dt = float(C["physics_dt_s"]), float(C["policy_dt_s"])
        self.kp, self.kd = RL.pd_gains(self.armature, C["natural_freq_hz"], C["damping_ratio"])
        self.latency_s = RL.action_latency_s(self.decl)

    # ------------------------------------------------------------------ limits
    def limits(self) -> dict:
        """Per joint (model order): speed limit (rad/s, the motor curve's end), torque limit (N m), armature (kg m^2),
        the curve (X1, X2, Y1, Y2), kp, kd."""
        g = lambda f: [float(self.motor[k][f]) for k in self.keys]
        return {"joints": list(self.joint_names), "speed_rad_s": g("X2"), "torque_nm": g("Y1"),
                "armature": g("armature"), "curve": {f: g(f) for f in ("X1", "X2", "Y1", "Y2")},
                "kp": self.kp.tolist(), "kd": self.kd.tolist(), "physics_dt_s": self.physics_dt,
                "policy_dt_s": self.policy_dt, "action_latency_s": self.latency_s}

    # ------------------------------------------------------------------ the model
    def _template(self, prefix: str, lod: str):
        root = ET.parse(self.here / self.decl["body"]["model"]).getroot()
        meshdir = self.here / self.decl["body"]["meshes"][lod]
        if lod == "fine" and not meshdir.is_dir():          # the fine meshes are not in git (tools/make_model.py)
            meshdir = self.here / self.decl["body"]["meshes"]["standard"]
        for m in root.find("asset").findall("mesh"):
            m.set("file", str(meshdir / Path(m.get("file")).name))
        RL.set_armature(root, self.decl, lambda n: short(n) if short(n) in self.decl["motors"]["assign"] else None)
        for el in root.iter():
            for a in NAME_ATTRS:
                v = el.get(a)
                if v is not None:
                    el.set(a, prefix + v)
        return root

    def mount(self, scene: ET.Element, prefix: str, pos=(0.0, 0.0, 0.0), yaw: float = 0.0, lod: str = "standard",
              self_collision: bool = True, fixed_base: bool = False) -> dict:
        """Add the robot to a scene's XML tree: the trunk at pos + the stand height ([rest] base_z_m), facing yaw.
        Robot geoms are contype 4 / conaffinity 0 (they touch what carries conaffinity bit 4: the floor, a ball; never
        another robot or themselves); self-collision through explicit pairs (body.toml [self_collision]); one torque
        motor per joint (name <prefix>m_<joint>, ctrlrange the vendor's torque limit)."""
        t = self._template(prefix, lod)
        sc = SC.plan(t, self.decl["self_collision"], prefix=prefix) if self_collision else None
        for sec in ("default", "asset"):
            src = t.find(sec)
            if src is None:
                continue
            dst = scene.find(sec)
            if dst is None:
                dst = ET.SubElement(scene, sec)
            for el in src:
                dst.append(el)
        base = t.find("worldbody").find("body")
        if fixed_base:
            for j in base.findall("freejoint") + [j for j in base.findall("joint") if j.get("type") == "free"]:
                base.remove(j)
        R = self.decl["rest"]
        base.set("pos", _fmt(np.asarray(pos, float) + np.array([0.0, 0.0, float(R["base_z_m"])])))
        base.set("quat", _fmt((math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))))
        scene.find("worldbody").append(base)
        if sc is not None:
            SC.add_pairs(scene, sc)
        act = scene.find("actuator")
        if act is None:
            act = ET.SubElement(scene, "actuator")
        for j, tau in zip(self.joint_names, self.tau_max):
            ET.SubElement(act, "motor", name=f"{prefix}m_{j}", joint=prefix + j, ctrlrange=f"{-float(tau)!r} {float(tau)!r}")
        return {**SC.info(sc), "prefix": prefix, "base": base.get("name"),
                "joints": [prefix + j for j in self.joint_names]}

    def robot_only_xml(self, lod: str = "standard", floor: bool = True, fixed_base: bool = False,
                       self_collision: bool = True) -> str:
        """The robot alone (at the vendor's physics step, [controller] physics_dt_s), on a floor (conaffinity 4)."""
        root = ET.Element("mujoco", model=f"{self.name}_robot_only")
        ET.SubElement(root, "compiler", angle="radian", autolimits="true")
        ET.SubElement(root, "option", timestep=repr(self.physics_dt), integrator="implicitfast")
        for sec in ("default", "asset", "worldbody"):
            ET.SubElement(root, sec)
        if floor:
            ET.SubElement(root.find("worldbody"), "geom", name="floor", type="plane", size="0 0 1", contype="1",
                          conaffinity="5", condim="3", friction="1 0.005 0.0001")
        self.mount(root, "", lod=lod, fixed_base=fixed_base, self_collision=self_collision)
        ET.indent(root, space="  ")
        return ET.tostring(root, encoding="unicode") + "\n"

    def rest_qpos(self, model, prefix: str = "") -> np.ndarray:
        """model.qpos0 with the joints at [rest] joints (the vendor's initial pose; unlisted joints at 0)."""
        q = model.qpos0.copy()
        for j, v in (self.decl["rest"].get("joints") or {}).items():
            q[model.jnt_qposadr[model.joint(prefix + j).id]] = float(v)
        return q

    # ------------------------------------------------------------------ the platform's PD
    def pd(self, model, prefix: str = "", physics_dt: float | None = None, latency_s: float | None = None,
           sensing=None, gains: str = "fixed", feedforward: bool = False):
        """The platform's PD for one robot. sensing: None (exact joint state) or the seed / (seed, stream) of the
        body's joint sensing (bodies/sensing.py, [sensing]); gains "capped" lets write() take the agent's kp / kd
        (any non-negative values, clipped at the simulator's stability bound, gain_bounds), feedforward=True a
        feed-forward torque (only where [lowlevel] interface says the real low-level command accepts them)."""
        return JointPD(self, model, prefix, self.physics_dt if physics_dt is None else physics_dt,
                       self.latency_s if latency_s is None else latency_s, sensing=sensing, gains=gains,
                       feedforward=feedforward)

    def gain_bounds(self, dt: float | None = None):
        """(kp_max, kd_max) per joint (model order): the simulator's numerical-stability bound at the PD step dt
        (default the body's physics_dt_s) from [lowlevel.stability] (bodies/gainbound.py: kp 4 I / dt^2; kd none with
        the damping integrated implicitly, [controller] pd_damping, else 2 I / dt), or None when the body's real
        low-level command takes no gains (no [lowlevel.stability])."""
        from . import gainbound as GB
        if "stability" not in (self.decl.get("lowlevel") or {}):
            return None
        return GB.bounds(GB.from_decl(self.decl, self.keys), self.physics_dt if dt is None else float(dt),
                         SV.implicit_damping(self.decl))


class JointPD:
    """The platform's joint PD (the vendor's gains from the armature: kp = J w^2, kd = 2 zeta J w; [controller])
    with the body's action latency: a command given at step k acts from step k + round(latency / dt). The law is the
    platform's: tau = kp (q_target - q_m) + kd (qd_target - qd_m) + tau_ff, on the measured joint state (q_m, qd_m:
    bodies/sensing.py when sensing is on, else the exact state); kp / kd the platform's unless the body's real
    command takes gains and the sport enabled them (gains="capped": any non-negative values; above the simulator's
    stability bound, kp_max / kd_max, clipped to it and counted in gain_clips), tau_ff only with feedforward. Its
    torques go through servo.Actuators (the vendor's torque-speed curve and torque limit; the only writer of
    d.ctrl)."""

    def __init__(self, body: VendorBody, model, prefix: str, dt: float, latency_s: float, sensing=None,
                 gains: str = "fixed", feedforward: bool = False):
        jid = [model.joint(prefix + j).id for j in body.joint_names]
        self.qadr = np.array([model.jnt_qposadr[i] for i in jid], int)
        self.vadr = np.array([model.jnt_dofadr[i] for i in jid], int)
        aid = [model.actuator(f"{prefix}m_{j}").id for j in body.joint_names]
        self.kp, self.kd = body.kp.copy(), body.kd.copy()
        S = (body.decl.get("lowlevel") or {}).get("stability")
        self.act = SV.Actuators(model, aid, self.vadr, body.tau_max, dt, envelope=SV.unitree_envelope(body.decl, body.keys),
                                implicit=SV.implicit_damping(body.decl),
                                inertia=None if not S else [float(S["inertia_kg_m2"][k]) for k in body.keys])
        self.delay = max(0, int(round(latency_s / dt)))
        self.queue: list = []
        self.target = None
        self.sense = None
        if sensing is not None:              # imported only when used (bodies/sensing.py)
            from . import sensing as SN
            self.sense = SN.make(body.decl, body.keys, sensing)
        if gains not in ("fixed", "capped"):
            raise ValueError('gains must be "fixed" or "capped"')
        caps = body.gain_bounds(dt)
        iface = str((body.decl.get("lowlevel") or {}).get("interface", ""))
        if gains == "capped" and (caps is None or "gains" not in iface):
            raise ValueError(f"{body.name}: its real low-level command takes no gains ([lowlevel] interface "
                             f"{iface!r}, no [lowlevel.stability])")
        if feedforward and "torque" not in iface:
            raise ValueError(f"{body.name}: [lowlevel] interface {iface!r} takes no feed-forward torque")
        self.gains_mode, self.feedforward = gains, bool(feedforward)
        self.kp_max, self.kd_max = caps if caps is not None else (None, None)
        self.gain_clips = np.zeros((2, len(body.keys)), dtype=np.int64)   # commands whose kp (0) / kd (1) were clipped
        self.tau_max = np.asarray(body.tau_max, float)

    def reset(self, q):
        q = np.asarray(q, float).copy()
        self.target = q
        self.queue = [(q.copy(), None, None, None, None) for _ in range(self.delay)]
        self.act.reset()
        if self.sense is not None:
            self.sense.clear()                   # the stream goes on (seeded once, at construction)

    def check(self, kp=None, kd=None, tau=None):
        """None, or why this command's gains / feed-forward are refused (the sport answers with it): gains when the
        sport did not enable them, or negative / non-finite; gains above the stability bound are not refused (write()
        clips them)."""
        if (kp is not None or kd is not None) and self.gains_mode != "capped":
            return "kp / kd are the platform's (gains fixed)"
        if tau is not None and not self.feedforward:
            return "feed-forward torques are not enabled"
        for v, cap, name in ((kp, self.kp_max, "kp"), (kd, self.kd_max, "kd")):
            if v is None:
                continue
            a = np.broadcast_to(np.asarray(v, float), cap.shape)
            if not np.all(np.isfinite(a)) or (a < 0).any():
                return f"{name} must be finite and >= 0"
        if tau is not None and not np.all(np.isfinite(np.asarray(tau, float))):
            return "tau must be finite"
        return None

    def _clip(self, v, k):
        if v is None:
            return None
        cap = self.kp_max if k == 0 else self.kd_max
        a = np.broadcast_to(np.asarray(v, float), cap.shape)
        over = a > cap * (1.0 + 1e-9)
        if not over.any():
            return a
        self.gain_clips[k, over] += 1
        return np.where(over, cap, a)

    def measured(self, d):
        """The joint state as the sensors report it: (q, qd) of the latest PD step (no new draw; the exact state when
        sensing is off or before the first step)."""
        if self.sense is not None and self.sense.last is not None:
            return self.sense.last[0].copy(), self.sense.last[1].copy()
        return d.qpos[self.qadr].copy(), d.qvel[self.vadr].copy()

    def write(self, d, q_target, qd_target=None, kp=None, kd=None, tau=None):
        """One physics step: the command enters the latency queue; the PD acts on the one that has arrived, on the
        measured joint state. kp / kd / tau: see the class (refused with ValueError when check() refuses them; gains
        above the stability bound clipped to it and counted in gain_clips)."""
        why = self.check(kp, kd, tau) if (kp is not None or kd is not None or tau is not None) else None
        if why:
            raise ValueError(why)
        cp = lambda x: None if x is None else np.array(x, float, copy=True)  # noqa: E731
        kp, kd = self._clip(kp, 0), self._clip(kd, 1)
        self.queue.append((np.asarray(q_target, float).copy(), cp(qd_target), cp(kp), cp(kd), cp(tau)))
        self.target, qd_t, kp_t, kd_t, tau_t = self.queue.pop(0)
        q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
        if self.sense is not None:
            q, qd = self.sense.measure(q, qd)
        qd_t = 0.0 if qd_t is None else qd_t
        kp_t = self.kp if kp_t is None else kp_t
        kd_t = self.kd if kd_t is None else kd_t
        tau = kp_t * (self.target - q) + kd_t * (qd_t - qd)
        if tau_t is not None:
            tau = tau + np.clip(tau_t, -self.tau_max, self.tau_max)
        return self.act.write(d, tau, kd_t)


def load(here: Path) -> VendorBody:
    return VendorBody(here)


# ------------------------------------------------------------------------------------------------ provenance
def make_model(robot_dir: Path, src_xml: Path, decimate: float = 0.25) -> dict:
    """model.xml from a vendor MJCF (a developer step; needs trimesh and fast-simplification for meshes/): the robot's
    body tree, inertias, joint ranges and armature unchanged; dropped: lights, the floor, textures and materials of the
    floor, sensors, the vendor's actuators (mount() adds torque motors at the body.toml limits), keyframes, <option>;
    collision geoms become robot geoms (contype 4, conaffinity 0), visual geoms stay out of contacts; meshes_fine/ gets
    the vendor's meshes unchanged, meshes/ decimated copies (quadric error metrics, `decimate` of the faces)."""
    robot_dir, src_xml = Path(robot_dir), Path(src_xml)
    root = ET.parse(src_xml).getroot()
    out = ET.Element("mujoco", model=root.get("model", robot_dir.name))
    ET.SubElement(out, "compiler", angle="radian", autolimits="true")
    classes = {}
    dflt = root.find("default")
    if dflt is not None:                                 # the vendor's default classes (geom groups / contacts)
        out.append(dflt)
        for d in dflt.iter("default"):
            g = d.find("geom")
            if g is not None and d.get("class"):
                classes[d.get("class")] = g
                if g.get("contype", "1") != "0" or g.get("conaffinity", "1") != "0":
                    g.set("contype", "4")
                    g.set("conaffinity", "0")
    asset = ET.SubElement(out, "asset")
    meshdir = src_xml.parent / (root.find("compiler").get("meshdir", "") if root.find("compiler") is not None else "")
    fine, coarse = robot_dir / "meshes_fine", robot_dir / "meshes"
    for d in (fine, coarse):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
    faces = 0
    for m in root.find("asset").findall("mesh"):
        f = Path(m.get("file"))
        shutil.copy2(meshdir / f, fine / f.name)
        faces += _decimate(meshdir / f, coarse / (f.stem + ".stl"), decimate)
        asset.append(ET.Element("mesh", name=m.get("name"), file=f.stem + ".stl"))
    wb = ET.SubElement(out, "worldbody")
    base = next(b for b in root.find("worldbody").findall("body"))
    for g in base.iter("geom"):
        cls = classes.get(g.get("class") or "")
        ct = g.get("contype", cls.get("contype", "1") if cls is not None else "1")
        ca = g.get("conaffinity", cls.get("conaffinity", "1") if cls is not None else "1")
        if ct != "0" or ca != "0":
            g.set("contype", "4")
            g.set("conaffinity", "0")
    for j in base.iter("joint"):
        for a in ("actuatorfrclimited",):
            j.attrib.pop(a, None)
    wb.append(base)
    ET.indent(out, space="  ")
    (robot_dir / "model.xml").write_text(ET.tostring(out, encoding="unicode") + "\n")
    return {"meshes": len(list(fine.iterdir())), "faces_standard": faces}


def _decimate(src: Path, dst: Path, frac: float) -> int:
    import fast_simplification
    import trimesh
    m = trimesh.load(src, force="mesh", process=True)
    target = max(200, int(len(m.faces) * frac))
    if len(m.faces) > target:
        v2, f2 = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32),
                                              target_reduction=1.0 - target / len(m.faces))
        m = trimesh.Trimesh(v2, f2, process=True)
    m.export(dst)
    return int(len(m.faces))
