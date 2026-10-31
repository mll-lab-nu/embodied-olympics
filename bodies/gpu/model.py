"""A sport's twin model as one self-contained MJCF file (numpy and the standard library; no GPU): the match robot's
model with its mesh files replaced by inline vertex / face lists and its visual-only meshes dropped, so the file
works in a seat (no host paths) and compiles to the same physics.

    from bodies.gpu import model as TM
    xml = TM.self_contained(xml)          # every <mesh file=...> a geom collides with inlined; visual meshes dropped
    TM.same_physics(xml_a, xml_b)         # [] when both compile to the same bodies, joints, inertias and geoms that
                                          # collide (the check a sport's test runs)

A geom is visual-only when it is a mesh with contype = conaffinity = 0 (its own or its default class's) and no
<pair> names it; its body keeps its <inertial> (a body without one would change mass: refused).
"""
from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def read_stl(path) -> tuple[np.ndarray, np.ndarray]:
    """(vertices (n, 3), faces (m, 3)) of a binary or ASCII STL, duplicate vertices merged."""
    data = Path(path).read_bytes()
    tri = None
    if len(data) >= 84:
        n = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=n, offset=84)
            tri = rec["v"].astype(np.float64)
    if tri is None:
        pts = [list(map(float, ln.split()[1:4])) for ln in data.decode(errors="replace").splitlines()
               if ln.strip().startswith("vertex")]
        tri = np.asarray(pts, float).reshape(-1, 3, 3)
    flat = tri.reshape(-1, 3)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    return uniq, inv.reshape(-1, 3)


def _classes(root):
    out = {}
    for d in root.iter("default"):
        g = d.find("geom")
        if d.get("class"):
            out[d.get("class")] = g
    return out


def self_contained(xml: str, base_dir: str | None = None) -> str:
    """The model with its collision meshes inline and its visual-only meshes dropped (module docstring). base_dir:
    where relative mesh paths start (default: absolute paths only)."""
    root = ET.fromstring(xml)
    asset = root.find("asset")
    cls = _classes(root)
    paired = set()
    for p in root.iter("pair"):
        paired |= {p.get("geom1"), p.get("geom2")}
    meshdir = None
    comp = root.find("compiler")
    if comp is not None and comp.get("meshdir"):
        meshdir = comp.get("meshdir")
    used = set()
    for b in root.iter("body"):
        for g in list(b.findall("geom")):
            c = cls.get(g.get("class", ""))
            get = lambda k, dflt: g.get(k, c.get(k, dflt) if c is not None else dflt)  # noqa: E731
            is_mesh = g.get("mesh") is not None or get("type", "sphere") == "mesh"
            if is_mesh and get("contype", "1") == "0" and get("conaffinity", "1") == "0" and g.get("name") not in paired:
                if b.find("inertial") is None:
                    raise ValueError(f"body {b.get('name')}: no <inertial>; dropping its visual mesh changes its mass")
                b.remove(g)
                continue
            if g.get("mesh"):
                used.add(g.get("mesh"))
    if asset is not None:
        for m in list(asset.findall("mesh")):
            name = m.get("name") or Path(m.get("file", "")).stem
            if name not in used:
                asset.remove(m)
                continue
            if m.get("file") is None:
                continue
            f = Path(m.get("file"))
            if not f.is_absolute():
                f = Path(base_dir or ".") / (meshdir or "") / f
            v, fc = read_stl(f)
            del m.attrib["file"]
            m.set("name", name)
            m.set("vertex", " ".join(f"{x:.9g}" for x in v.reshape(-1)))
            m.set("face", " ".join(str(int(x)) for x in fc.reshape(-1)))
    if comp is not None and "meshdir" in comp.attrib:
        del comp.attrib["meshdir"]
    return ET.tostring(root, encoding="unicode")


def same_physics(xml_a: str, xml_b: str, steps: int = 200) -> list[str]:
    """[] when both models compile to the same masses, inertias, joints and collision geoms and step identically
    from qpos0 for `steps` physics steps (MuJoCo C), else what differs."""
    import mujoco
    a, b = mujoco.MjModel.from_xml_string(xml_a), mujoco.MjModel.from_xml_string(xml_b)
    out = []
    for f in ("nq", "nv", "nu", "nbody", "njnt", "npair", "nexclude"):
        if getattr(a, f) != getattr(b, f):
            out.append(f"{f}: {getattr(a, f)} vs {getattr(b, f)}")
    if out:
        return out
    for f in ("body_mass", "body_inertia", "body_ipos", "jnt_range", "actuator_ctrlrange", "opt.timestep"):
        x = eval(f"a.{f}")  # noqa: S307 (model fields)
        y = eval(f"b.{f}")  # noqa: S307
        if not np.allclose(x, y, rtol=1e-9, atol=1e-12):
            out.append(f)
    if out:
        return out
    da, db = mujoco.MjData(a), mujoco.MjData(b)
    for _ in range(steps):
        mujoco.mj_step(a, da)
        mujoco.mj_step(b, db)
    d = float(np.abs(da.qpos - db.qpos).max())
    if d > 1e-9:
        out.append(f"qpos after {steps} steps differs by {d:.3g}")
    return out
