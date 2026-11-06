"""The default renderer: MuJoCo's own rasterizer (CPU with MUJOCO_GL=osmesa, GPU with egl), real time.

The scene is compiled once from its MJCF text with spare world-body cameras added; each CameraDef is drawn by
setting one spare camera's pose and vertical field of view exactly (cam_pos / cam_quat / cam_fovy), so the picture
follows CameraDef.project to the pixel. The renderer keeps its own MjModel / MjData: the match's world is never
touched. A presentation scene (Scene.match set; spectators only) is drawn only when its kinematics equal the match
scene's (scene_check.same_kinematics); every renderer built on this one inherits the check."""
from __future__ import annotations

import math

import numpy as np

from ..base import CameraDef, Renderer, RendererUnavailable, Scene, as_cameras

SPARE = "_ro_cam"


def release_current():
    """With MUJOCO_GL=osmesa: leave no OSMesa context current in this thread. MuJoCo's osmesa GLContext.free() (also
    from a garbage-collection pass, which runs in whichever thread allocates) unbinds a context only when it is current
    in the calling thread; destroyed from another thread, it stays current in the thread that drew with it, and that
    thread's next OSMesaMakeCurrent touched the freed context: a segfault (core/tests/test_core.py on the CI hosts,
    10-31). mujoco.Renderer.render() makes its context current itself, so releasing it after drawing costs nothing."""
    import os
    if os.environ.get("MUJOCO_GL", "").lower() != "osmesa":
        return
    try:
        from OpenGL import GL, osmesa
        if osmesa.OSMesaGetCurrentContext():
            osmesa.OSMesaMakeCurrent(None, None, GL.GL_FLOAT, 0, 0)
    except Exception:  # noqa: BLE001  (no OSMesa here: nothing was current)
        pass


def camera_quat(cam: CameraDef):
    """MuJoCo camera frame: x = image right, y = image up, looking along -z."""
    import mujoco as mj
    right, up, fwd = cam.basis()
    R = np.column_stack([right, up, -fwd])
    q = np.zeros(4)
    mj.mju_mat2Quat(q, R.reshape(-1))
    return q


def compile_spec(spec, n_cams: int, size):
    """Add n spare cameras and make the off-screen buffer at least `size` (w, h); returns the compiled model."""
    g = spec.visual.global_
    g.offwidth, g.offheight = max(int(g.offwidth), int(size[0])), max(int(g.offheight), int(size[1]))
    for i in range(n_cams):
        spec.worldbody.add_camera(name=f"{SPARE}{i}", pos=[0, 0, 0], quat=[1, 0, 0, 0], fovy=45)
    return spec.compile()


def visual_opts(spec, opts: dict):
    """The drawing-only options (plane_grid, msaa) applied to an MjSpec (no kinematic change)."""
    import mujoco as mj
    grid = (opts or {}).get("plane_grid") or {}
    for name, spacing in grid.items():
        g = spec.geom(str(name))
        if g is None or g.type != mj.mjtGeom.mjGEOM_PLANE:
            raise ValueError(f"plane_grid: no plane geom named {name!r} in the scene")
        g.size = [g.size[0], g.size[1], float(spacing)]
    if (opts or {}).get("msaa") is not None:
        spec.visual.quality.offsamples = int(opts["msaa"])
    return spec


def load_spec(scene: Scene):
    import mujoco as mj
    if scene.engine != "mujoco":
        raise RendererUnavailable("mujoco", f"scene engine {scene.engine!r} is not MJCF")
    return mj.MjSpec.from_string(scene.xml, assets=dict(scene.assets or {}))


def add_markers(scn, markers) -> int:
    """Draw a state's visual-only markers (the render state's optional "markers" key) into a built MjvScene: each a
    dict {"type": "capsule", "from": [x, y, z], "to": [x, y, z], "radius": r, "rgba": [r, g, b, a]} in world
    coordinates (a translucent rgba is drawn in MuJoCo's transparent pass). They never touch the model or the
    physics; markers beyond the scene's free geom slots are dropped. Returns how many were drawn."""
    if not markers:
        return 0
    import mujoco as mj
    n = 0
    eye = np.eye(3).ravel()
    for mk in markers:
        if scn.ngeom >= scn.maxgeom:
            break
        if mk.get("type", "capsule") != "capsule":
            continue
        p0 = np.asarray(mk["from"], dtype=np.float64)
        p1 = np.asarray(mk["to"], dtype=np.float64)
        rgba = np.asarray(mk.get("rgba", (1.0, 1.0, 1.0, 0.5)), dtype=np.float32)
        g = scn.geoms[scn.ngeom]
        mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), eye, rgba)
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, float(mk["radius"]), p0, p1)
        g.rgba[:] = rgba
        scn.ngeom += 1
        n += 1
    return n


class MujocoRenderer(Renderer):
    name = "mujoco"
    title = "MuJoCo"
    realtime = True
    needs_gpu = False
    label = None                           # the competition picture: no tag

    def __init__(self, scene: Scene, n_cams: int = 8, size=(640, 480), **opts):
        super().__init__(scene, **opts)
        try:
            import mujoco  # noqa: F401
        except ImportError as exc:                     # pragma: no cover - the sim images have it
            raise RendererUnavailable(self.name, "the mujoco Python package is missing", "mujoco") from exc
        self._n, self._size = int(n_cams), tuple(size)
        self._build()

    # ---------------------------------------------------------------- model
    def make_spec(self):
        """The MjSpec to draw (subclasses change only visual properties). Options (core 0.5.4, the camera-only
        simplification, core/observe.camera_opts; cull and far_lod: _vis_init, core 0.5.31): plane_grid {plane geom
        name: render grid spacing (m)}, the third
        size of those planes (MuJoCo draws a plane as squares of that size; contact ignores it); msaa: the offscreen
        multisampling (visual/quality offsamples; 0 = off)."""
        spec = load_spec(self.scene)
        return visual_opts(spec, self.opts)

    def _build(self):
        import mujoco as mj
        self.close()
        self.m = compile_spec(self.make_spec(), self._n, self._size)
        if self.scene.match is not None:                # a presentation scene: same kinematics as the match scene
            from ..scene_check import same_kinematics
            bad = same_kinematics(compile_spec(load_spec(self.scene.match), self._n, self._size), self.m)
            if bad:
                raise RuntimeError(f"{self.name}: the presentation scene's kinematics differ from the match scene: "
                                   f"{bad[:8]}")
        self.d = mj.MjData(self.m)
        self.cam_ids = [self.m.camera(f"{SPARE}{i}").id for i in range(self._n)]
        self._r = {}
        self._vis_init()

    # ---------------------------------------------------------------- per-camera visibility (core 0.5.31)
    HIDDEN = 5                             # a geom group no default MjvOption draws (groups 0-2 are drawn)

    def _vis_init(self):
        """camera_lod `cull` and `far_lod` (core 0.5.31, racing_full race 11-04): per camera, before its scene is
        built, the geoms it cannot see are moved to group HIDDEN (our own model copy; restored after the job).
        cull: a geom whose bounding sphere (geom_rbound around geom_xpos) lies wholly outside the camera's view
        frustum is not sent to OpenGL: the picture is pixel-identical (it would be clipped anyway), the vertex work
        is saved. far_lod {"distance_m": D, "group": G}: a body with geoms of group G (a simplified look, hidden by
        default) is drawn with them instead of its other geoms when it is more than D m from the camera."""
        m = self.m
        self._grp0 = np.array(m.geom_group, dtype=np.int32).copy()
        self._cull = bool((self.opts or {}).get("cull"))
        lod = (self.opts or {}).get("far_lod") or {}
        self._lod_d = float(lod.get("distance_m", 0) or 0)
        g = int(lod.get("group", 4))
        far = self._grp0 == g
        bodies = np.unique(np.asarray(m.geom_bodyid)[far]) if far.any() else np.zeros(0, int)
        inlod = np.isin(np.asarray(m.geom_bodyid), bodies)
        self._lod_far = far if self._lod_d > 0 else np.zeros(m.ngeom, bool)
        self._lod_near = inlod & ~far & (self._grp0 <= 2) if self._lod_d > 0 else np.zeros(m.ngeom, bool)
        self._plane = np.asarray(m.geom_type) == __import__("mujoco").mjtGeom.mjGEOM_PLANE
        self._vis_on = self._cull or bool(self._lod_far.any())

    def _visible(self, cam) -> np.ndarray:
        """The geom groups for drawing camera `cam` (the state already set): see _vis_init."""
        m, d = self.m, self.d
        grp = self._grp0.copy()
        if self._lod_far.any():
            bd = np.linalg.norm(np.asarray(d.xpos) - np.asarray(cam.pos, float), axis=1)
            far_b = bd[np.asarray(m.geom_bodyid)] > self._lod_d
            grp[self._lod_near & far_b] = self.HIDDEN
            grp[self._lod_far & far_b] = 2
            grp[self._lod_far & ~far_b] = self.HIDDEN
        if self._cull:
            right, up, fwd = cam.basis()
            c = np.asarray(d.geom_xpos) - np.asarray(cam.pos, float)
            r = np.asarray(m.geom_rbound) * 1.001 + 1e-3
            z, x, y = c @ fwd, c @ right, c @ up
            tv = math.tan(math.radians(cam.fovy_deg) / 2)
            th = tv * cam.width / cam.height
            keep = z > -r
            for a, t in ((x, th), (-x, th), (y, tv), (-y, tv)):      # side planes through the eye: a <= t z
                keep &= (a - t * z) / math.sqrt(1 + t * t) <= r
            keep |= self._plane | (np.asarray(m.geom_rbound) <= 0)
            grp[~keep] = self.HIDDEN
        return grp

    def _renderer(self, w, h):
        import mujoco as mj
        if (w, h) not in self._r:
            self._r[w, h] = mj.Renderer(self.m, height=h, width=w)
        return self._r[w, h]

    def set_state(self, state: dict):
        import mujoco as mj
        m, d = self.m, self.d
        q = np.asarray(state.get("qpos", d.qpos), dtype=float)
        if q.shape != (m.nq,):
            raise ValueError(f"state qpos has {q.size} values, the scene has nq={m.nq}")
        d.qpos[:] = q
        if m.nmocap:
            if "mocap_pos" in state:
                d.mocap_pos[:] = np.asarray(state["mocap_pos"], float).reshape(m.nmocap, 3)
            if "mocap_quat" in state:
                d.mocap_quat[:] = np.asarray(state["mocap_quat"], float).reshape(m.nmocap, 4)
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_camlight(m, d)

    # ---------------------------------------------------------------- drawing
    parallel_tiles = True                  # render(only=...) draws a share of a job's cameras pixel-identically, so
                                           # core/observe.TilePool may split a job's tiles over processes

    def render(self, state: dict, cameras: list, only=None) -> list:
        """One image per camera; `only` (indices): draw just those cameras, after setting every camera of the job
        (the far plane follows all of them), so the images equal those of drawing the whole job."""
        import mujoco as mj
        cams = as_cameras(cameras)
        w_max, h_max = max([c.width for c in cams] + [1]), max([c.height for c in cams] + [1])
        if len(cams) > self._n or w_max > self.m.vis.global_.offwidth or h_max > self.m.vis.global_.offheight:
            self._n = max(self._n, len(cams))
            self._size = (max(self._size[0], w_max), max(self._size[1], h_max))
            self._build()
        self.set_state(state)
        for cam, cid in zip(cams, self.cam_ids):
            self.m.cam_pos[cid] = cam.pos
            self.m.cam_quat[cid] = camera_quat(cam)
            self.m.cam_fovy[cid] = cam.fovy_deg
        mj.mj_camlight(self.m, self.d)                 # camera world poses from the new cam_pos / cam_quat
        self._clip(cams)
        out = []
        try:
            for i in (range(len(cams)) if only is None else only):
                cam, cid = cams[i], self.cam_ids[i]
                r = self._renderer(cam.width, cam.height)
                if self._vis_on:
                    self.m.geom_group[:] = self._visible(cam)
                r.update_scene(self.d, camera=cid)
                add_markers(r.scene, state.get("markers"))
                out.append(self.post(np.array(r.render(), dtype=np.uint8, copy=True), cam))
        finally:
            if self._vis_on:
                self.m.geom_group[:] = self._grp0
            release_current()                          # no context left current: freed from any thread, safely
        return out

    def _clip(self, cams):
        """MuJoCo clips at zfar * stat.extent: keep every geom of the current state inside every camera's far plane
        (a small scene seen from afar, or a body far from the scene centre, would otherwise vanish). Visualization
        only, on our own model copy."""
        if not cams:                                   # nothing to draw (e.g. a perception without images)
            return
        m, d = self.m, self.d
        ext = max(float(m.stat.extent), 1e-6)
        pts = np.asarray(d.geom_xpos) if m.ngeom else np.zeros((1, 3))
        rb = float(np.max(m.geom_rbound)) if m.ngeom else 0.0
        reach = max(float(np.max(np.linalg.norm(pts - np.asarray(c.pos), axis=1))) for c in cams) + rb
        if m.vis.map.zfar * ext < 1.05 * reach:
            m.vis.map.zfar = 1.05 * reach / ext

    def post(self, img, cam):
        return img

    def close(self):
        for r in getattr(self, "_r", {}).values():
            r.close()
        self._r = {}


RENDERER = MujocoRenderer
