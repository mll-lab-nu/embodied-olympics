"""The opponent's camera model calibrated against the seat's real images (opponent.EYE_PIX): shuttles in flight over
both halves drawn by scene.Eyes (the seat's renderer) in side 1's head cameras, the seat's detector (perceive.detect)
on each tile, against the projection of the true position (opponent.project, visible). Prints the detector's pixel
error (RMS, p50, p90 per axis), its misses where the model says visible, and its hits where the model says not.

    MUJOCO_GL=osmesa python diag/eyecal.py [N]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import court as C  # noqa: E402
import match as M  # noqa: E402
import opponent as OPP  # noqa: E402
import perceive as PC  # noqa: E402
import scene as SC  # noqa: E402


def main(n=300):
    g = M.G1Match()
    for _ in range(80):
        g.step()
    eyes = SC.Eyes(g.court)
    rng = np.random.default_rng(5)
    errs, miss, extra, seen = [], 0, 0, 0
    for i in range(n):
        p_own1 = np.array([rng.uniform(-1.2, 1.2), rng.uniform(-2.8, 2.8), rng.uniform(0.3, 2.8)])   # side 1's frame
        snap = g.snapshot_view()
        snap = dict(snap, sh=tuple(C.mirror(p_own1)), shv=(0.0, 3.0, -1.0), live=True)
        imgs, _ = eyes.frame(snap, 1)
        cams = SC.camera_poses(g.worlds[1].data.qpos, g.court)
        for img, cam in zip(imgs, cams):
            uvz = OPP.project(cam, p_own1)
            vis = OPP.visible(uvz)
            uv = PC.detect(img)
            if vis:
                seen += 1
                if uv is None:
                    miss += 1
                else:
                    errs.append([uv[0] - uvz[0], uv[1] - uvz[1], uvz[2]])
            elif uv is not None:
                extra += 1
    e = np.array(errs)
    out = {"visible": seen, "detected": len(e), "missed": miss, "detected_not_visible": extra,
           "rms_px": np.sqrt(np.mean(e[:, :2] ** 2, axis=0)).round(3).tolist(),
           "bias_px": e[:, :2].mean(axis=0).round(3).tolist(),
           "p50_abs_px": np.percentile(np.abs(e[:, :2]), 50, axis=0).round(3).tolist(),
           "p90_abs_px": np.percentile(np.abs(e[:, :2]), 90, axis=0).round(3).tolist(),
           "depth_m": [round(float(e[:, 2].min()), 2), round(float(e[:, 2].max()), 2)],
           "quantiles_u": np.percentile(e[:, 0], np.linspace(0, 100, 21)).round(3).tolist(),
           "quantiles_v": np.percentile(e[:, 1], np.linspace(0, 100, 21)).round(3).tolist(),
           "miss_rate": round(miss / max(1, seen), 4)}
    print(json.dumps(out))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
