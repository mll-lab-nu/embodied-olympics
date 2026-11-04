"""The receiver's training assets from the match's own code (run with the match's Python: mujoco 3.3.7, the repository on
the path; from sports/beachvolleyball):

    python receiver/train/make_assets.py boxes                  -> receiver/train/body_boxes.json
    python receiver/train/make_assets.py serves N SEED0 SEEDS   -> receiver/train/serves.npz

boxes: every robot part the ball meets as "body" in the match (world.py World.parts: the collision geoms but the palms
and the hands they cover), as an oriented box around its collision hull in its body's frame (axes by PCA of the hull's
vertices, half sizes their extent): the training checks the ball against these boxes (a box holds its hull, so a
touch in training is at least a touch in the match). The feet's 5 mm spheres are left out.
serves: SEEDS x N legal services drawn as b9.services draws them (any depth, any apex, any wind; the receiving half
x > 0), seeds SEED0 .. SEED0 + SEEDS - 1 (the test bench uses seeds 41 and 43: keep away from them).
"""
from __future__ import annotations

import json
import sys
import tomllib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPORT = HERE.parents[1]
sys.path[:0] = [str(SPORT), str(SPORT.parents[1]), str(SPORT.parents[1] / "framework")]


def hull_points(M, g):
    """The geom's collision hull's vertices (or surface points of a primitive) in its body's frame."""
    import mujoco
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, M.geom_quat[g])
    R = R.reshape(3, 3)
    t = M.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        k = M.geom_dataid[g]
        v = M.mesh_vert[M.mesh_vertadr[k]:M.mesh_vertadr[k] + M.mesh_vertnum[k]]
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        r, h = M.geom_size[g][:2]
        a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        ring = np.c_[r * np.cos(a), r * np.sin(a)]
        v = np.r_[np.c_[ring, np.full(32, h)], np.c_[ring, np.full(32, -h)]]
    else:
        raise SystemExit(f"geom {M.geom(g).name}: type {t} not handled")
    return v @ R.T + M.geom_pos[g]


def obb(points):
    c0 = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c0, full_matrices=False)
    R = vt.T                                              # columns: the box's axes in the body frame
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    local = (points - c0) @ R
    lo, hi = local.min(axis=0), local.max(axis=0)
    centre = c0 + R @ ((lo + hi) / 2)
    return centre, R, (hi - lo) / 2


def boxes():
    import mujoco
    from core.episode import load_plugin
    from core.sport import MatchConfig
    import plugin
    sport = load_plugin(str(SPORT / "plugin.py"))
    cfg = MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=1, first="A", action_level="low",
                      level=3, params=plugin.PIN)
    W = sport.build(cfg).W
    M = W.model
    out = []
    for g in W.parts[0]:
        if M.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:   # the feet's 5 mm spheres
            continue
        c, R, h = obb(hull_points(M, g))
        out.append({"geom": M.geom(g).name[3:], "body": M.body(M.geom_bodyid[g]).name[3:],
                    "centre": c.round(5).tolist(), "rot": R.round(6).tolist(), "half": h.round(5).tolist()})
    palm = {s: {"body": M.body(M.geom_bodyid[W.palms[0][k]]).name[3:], "pos": M.geom_pos[W.palms[0][k]].tolist(),
                "quat": M.geom_quat[W.palms[0][k]].tolist(), "half": M.geom_size[W.palms[0][k]].tolist()}
            for k, s in enumerate(("left", "right"))}
    path = HERE / "body_boxes.json"
    path.write_text(json.dumps({"boxes": out, "palms": palm}, indent=1) + "\n")
    print(path, len(out), "boxes; volume", round(sum(float(np.prod(2 * np.array(b["half"]))) for b in out), 4), "m^3")


def _serves(args):
    import b9
    n, seed = args
    S = tomllib.loads((SPORT / "sport.toml").read_text())["spec"]
    ball = S["ball"] | {"air_density_kg_m3": S["air_density_kg_m3"]}
    return [(p0, v0, w, d, a) for p0, v0, w, d, a in b9.services(n, seed, ball, S["wind_max_m_s"])]


def serves(n: int, seed0: int, seeds: int):
    with Pool(min(seeds, 32)) as pool:
        got = [s for part in pool.map(_serves, [(n, seed0 + k) for k in range(seeds)]) for s in part]
    p0, v0, w, d, a = (np.array(x, float) for x in zip(*got))
    path = HERE / "serves.npz"
    np.savez_compressed(path, p0=p0, v0=v0, wind=w, depth=d, apex=a, seeds=np.arange(seed0, seed0 + seeds), n=n)
    print(path, len(p0), "services; apex", np.percentile(a, [5, 50, 95]).round(2), "speed",
          np.percentile(np.linalg.norm(v0, axis=1), [5, 50, 95]).round(2))


if __name__ == "__main__":
    if sys.argv[1] == "boxes":
        boxes()
    else:
        serves(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
