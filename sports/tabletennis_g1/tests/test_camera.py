"""tabletennis_g1's players' cameras (core 0.5.5 every-step camera): the stream frame is the current step's, one row of
the 2 cameras; the tile processes draw the same pixels as one process; the camera-only simplification changes drawing
only. Draws a few images (osmesa). Run alone, in the sport's image:

    MUJOCO_GL=osmesa python3 sports/tabletennis_g1/tests/test_camera.py
"""
from __future__ import annotations

import io
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
for p in (str(SPORT / "sim"), str(SPORT), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

from core.sport import UNIT_OVER, MatchConfig  # noqa: E402

_KEEP: list = []                     # (osmesa: a renderer freed while others draw in the process spoils their images)


def _build(fmt="duel"):
    import plugin
    seats = ("A",) if fmt == "match" else ("A", "B")
    cfg = MatchConfig(sport="tabletennis_g1", format=fmt, seats=seats, seed=1, first="A",
                      level=1 if fmt == "match" else None, action_level="low")
    return plugin.SPORT.build(cfg)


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
    """camera_model "stream": every camera job holds one snapshot, of the step the world is at; the request path
    keeps the 2 x 4 history."""
    import plugin as PL
    m = _build()
    for m in _steps(m, 30):
        pass
    job, meta = m.camera_job("A")
    assert len(job["snaps"]) == 4 and "layout" not in job and meta["image_layout"] == PL.REQUEST_LAYOUT
    m.camera_model = "stream"
    for m in _steps(m, 120):
        for s in m.cfg.seats:
            job, meta = m.camera_job(s)
            assert len(job["snaps"]) == 1 and job["layout"] == "row"
            assert job["snaps"][0]["k"] == m.g.k and meta["view_steps"] == [m.g.k], (meta["view_steps"], m.g.k)
            assert meta["image_layout"] == PL.IMAGE_LAYOUT


def test_stream_image_is_one_row_and_tile_processes_are_pixel_identical():
    import plugin as PL
    m = _build()
    m.camera_model = "stream"
    jobs = [m.camera_job(s)[0] for m in _steps(m, 200) if m.k % 50 == 0 for s in ("A", "B")]
    one = {s: PL.View(s, procs=1) for s in ("A", "B")}
    two = {s: PL.View(s, procs=2) for s in ("A", "B")}
    _KEEP.extend(list(one.values()) + list(two.values()))
    try:
        for job in jobs:
            a = one[job["seat"]].draw(job["snaps"], job["layout"])
            b = two[job["seat"]].draw(job["snaps"], job["layout"])
            assert a == b, job["snaps"][0]["k"]
            assert _decode(a).shape == (360, 960, 3)
        grid = [dict(sn) for sn in jobs[0]["snaps"]] * 4                   # the request path: 2 cameras x 4 frames
        a, b = one["A"].draw(grid), two["A"].draw(grid)
        assert a == b and _decode(a).shape == (720, 1920, 3)
    finally:
        for v in two.values():
            v.close()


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


def test_camera_lod_changes_drawing_only():
    """The players' cameras draw the world's model (same bodies, joints, qpos layout and cameras) plus the marks
    mesh; sport.toml [observation.camera_lod] only swaps meshes (each where it was, within the 8 mm of
    camera_lod/NOTICE.md), coarsens the floor's render grid and turns multisampling off."""
    import mujoco as mj
    import plugin as PL
    import g1world as GW
    lod = PL.camera_lod()
    assert lod.get("meshes") and lod.get("plane_grid") and lod.get("msaa") == 0, lod
    world, full, fast = GW.model(GW.SIDES), PL.view_model(GW.SIDES, {}), PL.view_model(GW.SIDES, lod)
    for k in ("nbody", "njnt", "nq", "nmocap", "ncam"):
        assert getattr(world, k) == getattr(full, k) == getattr(fast, k), k
    assert full.ngeom == fast.ngeom == world.ngeom + 1                    # the marks mesh, visual only
    g = mj.mj_name2id(fast, mj.mjtObj.mjOBJ_GEOM, "view_marks")
    assert fast.geom_contype[g] == fast.geom_conaffinity[g] == 0
    for k in ("body_pos", "body_quat", "jnt_qposadr", "geom_bodyid", "geom_type", "geom_dataid", "qpos0"):
        assert np.array_equal(getattr(full, k), getattr(fast, k)), k
    for k in ("body_pos", "body_quat", "jnt_qposadr", "qpos0"):
        assert np.array_equal(getattr(world, k), getattr(full, k)), k
    mesh = full.geom_type == mj.mjtGeom.mjGEOM_MESH
    assert np.array_equal(full.geom_pos[~mesh], fast.geom_pos[~mesh])
    assert np.abs(_mesh_boxes(full, mesh) - _mesh_boxes(fast, mesh)).max() < 0.01   # each visual mesh where it was
    assert fast.mesh_facenum.sum() < 0.5 * full.mesh_facenum.sum()
    f = mj.mj_name2id(fast, mj.mjtObj.mjOBJ_GEOM, "floor")
    assert fast.geom_size[f][2] == lod["plane_grid"]["floor"] and fast.vis.quality.offsamples == 0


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
