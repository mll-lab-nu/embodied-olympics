"""Same scene (renderer rule 2): a non-default renderer draws the default renderer's scene. The geometry, kinematics,
cameras and the colour a viewer sees of every untextured geom must be identical; a re-textured surface keeps its mean
colour within TEXTURE_TOL. Only lights, materials (specular, shininess, reflectance, textures with the same mean
colour) and image quality may differ. The same rule as scripts/olympiad/showcase/looks.same_scene, without the
sport-specific decor exception (decor is presentation-only and never part of a renderer's player picture)."""
from __future__ import annotations

import numpy as np

SAME = ("nq", "nv", "nbody", "njnt", "ngeom", "nmesh", "ncam", "nmocap",
        "body_parentid", "body_pos", "body_quat", "body_mass", "jnt_type", "jnt_qposadr", "jnt_pos", "jnt_axis",
        "geom_type", "geom_bodyid", "geom_size", "geom_pos", "geom_quat", "geom_group", "geom_dataid",
        "mesh_vertnum", "mesh_vert", "mesh_face",
        "cam_mode", "cam_bodyid", "cam_pos", "cam_quat", "cam_fovy")
DEFAULT_RGBA = (0.5, 0.5, 0.5, 1.0)
TEXTURE_TOL = 0.02


def effective_rgba(m, g):
    rgba = m.geom_rgba[g]
    if m.geom_matid[g] >= 0 and np.allclose(rgba, DEFAULT_RGBA):
        return m.mat_rgba[m.geom_matid[g]]
    return rgba


def _texid(m, g):
    import mujoco as mj
    mid = m.geom_matid[g]
    return int(m.mat_texid[mid, mj.mjtTextureRole.mjTEXROLE_RGB]) if mid >= 0 else -1


def _mean_colour(m, g):
    """Mean drawn colour of a geom (texture mean x material/geom colour), 0..1 RGB."""
    rgba = np.asarray(effective_rgba(m, g)[:3], float)
    t = _texid(m, g)
    if t < 0:
        return rgba
    h, w, c = m.tex_height[t], m.tex_width[t], m.tex_nchannel[t]
    px = m.tex_data[m.tex_adr[t]:m.tex_adr[t] + h * w * c].reshape(-1, c)[:, :3]
    return rgba * (px.mean(0) / 255.0)


SPARE = "_ro_cam"          # the renderers' own spare cameras (renderers/mujoco), posed per frame: not scene cameras


def _scene_cams(m):
    return [i for i in range(m.ncam) if not (m.camera(i).name or "").startswith(SPARE)]


def same_scene(m0, m1) -> list:
    """Differences between the default model m0 and the renderer's model m1 (empty list = the same scene)."""
    bad = []
    c0, c1 = _scene_cams(m0), _scene_cams(m1)
    for name in SAME:
        a, b = np.asarray(getattr(m0, name)), np.asarray(getattr(m1, name))
        if name.startswith("cam_"):
            a, b = a[c0], b[c1]
        elif name == "ncam":
            a, b = np.asarray(len(c0)), np.asarray(len(c1))
        if np.shape(a) != np.shape(b) or not np.array_equal(a, b):
            bad.append(name)
    if bad:
        return bad
    if m0.vis.global_.fovy != m1.vis.global_.fovy:
        bad.append("vis.global.fovy")
    for g in range(m0.ngeom):
        t0, t1 = _texid(m0, g) >= 0, _texid(m1, g) >= 0
        if not t0 and not t1:
            if not np.allclose(effective_rgba(m0, g), effective_rgba(m1, g)):
                bad.append(f"colour of geom {m0.geom(g).name or g}")
        elif float(np.abs(_mean_colour(m0, g) - _mean_colour(m1, g)).max()) > TEXTURE_TOL:
            bad.append(f"mean colour of textured geom {m0.geom(g).name or g}")
    return bad
