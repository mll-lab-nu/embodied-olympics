"""badminton_g1's players' head cameras (BMX1, core 0.5.5): the every-step camera's frame is the current step's (with its
camera poses), one row of the 2 head cameras; the tile processes draw the same pixels as one process; the camera-only
simplification changes drawing only. Draws a few images (osmesa or egl). Run alone, in the sport's image:

    MUJOCO_GL=osmesa python3 sports/badminton_g1/tests/test_camera.py
"""
import io
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT), str(ROOT / "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)

from core.episode import load_plugin  # noqa: E402
from core.sport import UNIT_OVER, MatchConfig  # noqa: E402

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)
import plugin as PL  # noqa: E402  (the sport's modules, on sys.path once the plugin is loaded)
import scene as SC  # noqa: E402

_KEEP: list = []                     # (osmesa: a renderer freed while others draw in the process spoils their images)


def cfg(fmt):
    seats = ("A",) if fmt == "match" else ("A", "B")
    return MatchConfig(sport="badminton_g1", format=fmt, seats=seats, seed=1, level=1 if fmt == "match" else None,
                       first=None if len(seats) == 1 else "A", action_level="low")


def _steps(m, n):
    for _ in range(n):
        if m.phase().state == UNIT_OVER:
            m.resume()
        m.step()
        yield m


def _decode(png):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def test_stream_frame_is_the_current_step():
    """camera_model "stream": every camera job holds one snapshot, of the step the world is at (the history is every
    second step), with that step's camera poses; the request path keeps the 2 x 4 history."""
    m = SPORT.build(cfg("duel"))
    job, meta = m.camera_job("A")
    assert len(job["snaps"]) == 4 and "layout" not in job and meta["image_layout"] == PL.IMAGE_LAYOUT
    m.camera_model = "stream"
    for m in _steps(m, 150):
        for s in m.cfg.seats:
            job, meta = m.camera_job(s)
            assert len(job["snaps"]) == 1 and job["layout"] == "row"
            reviewing = len(m.g.points) > m.reviewed and not m.g.done
            if not reviewing:
                assert job["snaps"][0]["k"] == m.k and meta["view_steps"] == [m.k], (meta["view_steps"], m.k)
            assert len(meta["view_cameras"]) == 1 and meta["image_layout"] == PL.IMAGE_LAYOUT_STREAM


def test_stream_image_is_one_row_and_tile_processes_are_pixel_identical():
    m = SPORT.build(cfg("duel"))
    m.camera_model = "stream"
    jobs = [m.camera_job("A")[0] for m in _steps(m, 200) if m.k % 50 == 0]
    one, two = PL.Views(procs=1), PL.Views(procs=2)
    _KEEP.extend((one, two))
    try:
        for job in jobs:
            a, b = one.draw(job), two.draw(job)
            assert a == b, job["snaps"][0]["k"]
            assert _decode(a).shape == (360, 960, 3)
    finally:
        two.close()


def test_camera_lod_changes_drawing_only():
    import mujoco as mj
    lod = PL.camera_lod()
    assert lod.get("meshes") and lod.get("plane_grid") and lod.get("msaa") == 0, lod
    full, fast = SC.model(robots=2), SC.model(robots=2, lod=lod)
    for k in ("nbody", "njnt", "nq", "ngeom", "nmocap", "ncam"):
        assert getattr(full, k) == getattr(fast, k), k
    for k in ("body_pos", "body_quat", "jnt_qposadr", "geom_bodyid", "geom_type", "geom_dataid", "qpos0", "cam_pos",
              "cam_quat", "cam_fovy"):
        assert np.array_equal(getattr(full, k), getattr(fast, k)), k
    mesh = full.geom_type == mj.mjtGeom.mjGEOM_MESH
    assert np.array_equal(full.geom_pos[~mesh], fast.geom_pos[~mesh])
    assert _mesh_boxes(full, mesh).shape == _mesh_boxes(fast, mesh).shape
    assert np.abs(_mesh_boxes(full, mesh) - _mesh_boxes(fast, mesh)).max() < 0.005   # each visual mesh where it was
    assert fast.mesh_facenum.sum() < 0.6 * full.mesh_facenum.sum()
    g = mj.mj_name2id(fast, mj.mjtObj.mjOBJ_GEOM, "hall_floor")
    assert fast.geom_size[g][2] == lod["plane_grid"]["hall_floor"] and fast.vis.quality.offsamples == 0


def _mesh_boxes(m, mesh):
    """Each mesh geom's world bounding box at qpos0 (MuJoCo re-centres a mesh on its own inertia frame, so a
    simplified mesh's geom frame moves; its vertices stay where they were)."""
    import mujoco as mj
    d = mj.MjData(m)
    mj.mj_kinematics(m, d)
    out = []
    for g in np.nonzero(mesh)[0]:
        i = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        out.append(np.r_[w.min(axis=0), w.max(axis=0)])
    return np.array(out)


def main():
    bad = 0
    for name, f in [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]:
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
