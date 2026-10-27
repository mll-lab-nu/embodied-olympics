"""Camera reference check: does builtin_players' colour detector (detect_tiles) still find the ball and every robot's
id on the overhead tiles of a division? Random scenes (all robots of both teams on the field at random poses, some
on the cameras' seams and near the walls; the ball at random, also in the field margin), drawn by sim/camera.py with
the given tile size, read by detect_tiles with the published calibration (camera_defs), compared with the truth.

    python3 sports/soccer_ssl/screen/camera_check.py --division A --scenes 40 [--size 800x600]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
for p in (SPORT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--division", default="A")
    ap.add_argument("--scenes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--size", default=None, help="tile WxH (default: the layout's, 800x600)")
    a = ap.parse_args()
    import mujoco  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    from worldrun import use_division  # noqa: PLC0415

    use_division(a.division)
    import builtin_players as BP  # noqa: PLC0415
    from sim import camera  # noqa: PLC0415
    from sim import field as F  # noqa: PLC0415
    from sim.world import World  # noqa: PLC0415

    size = tuple(int(v) for v in a.size.split("x")) if a.size else None
    if size:
        camera.DEFAULT_SIZE[camera.DEFAULT_LAYOUT] = size
    w = World(seed=a.seed, cameras=True)
    cams = camera.camera_defs()
    cmap = {c["name"]: c for c in cams}
    rng = random.Random(a.seed)
    tot = dict(robots=0, found=0, id_ok=0, team_ok=0, ball=0, ball_found=0)
    pos_err, yaw_err, ball_err, misses, det_ms = [], [], [], [], []
    for sc in range(a.scenes):
        taken = []
        for rid in w.ids:
            for _ in range(200):
                if rng.random() < 0.25:  # on a seam
                    x = rng.choice((rng.uniform(-0.1, 0.1), rng.uniform(-F.HALF_L, F.HALF_L)))
                    y = rng.uniform(-0.1, 0.1) if abs(x) > 0.1 else rng.uniform(-F.HALF_W, F.HALF_W)
                else:
                    x, y = rng.uniform(-F.HALF_L - 0.2, F.HALF_L + 0.2), rng.uniform(-F.HALF_W - 0.15, F.HALF_W + 0.15)
                if all(math.hypot(x - p[0], y - p[1]) > 0.3 for p in taken):
                    break
            taken.append((x, y))
            w._reset_robot(rid, (x, y, rng.uniform(-math.pi, math.pi)))
        for _ in range(200):
            bx, by = rng.uniform(-F.WALL_X + 0.05, F.WALL_X - 0.05), rng.uniform(-F.WALL_Y + 0.05, F.WALL_Y - 0.05)
            if all(math.hypot(bx - p[0], by - p[1]) > 0.15 for p in taken):
                break
        w.ball.place(bx, by)
        mujoco.mj_forward(w.model, w.data)
        tiles = camera.render(w.model, w.data, w.camera_names, size=size)
        H, W = tiles[0].shape[:2]
        img = np.zeros((2 * H, 2 * W, 3), np.uint8)
        meta = []
        for i, (tile, cam) in enumerate(zip(tiles, cams)):
            x0, y0 = (i % 2) * W, (i // 2) * H
            img[y0:y0 + H, x0:x0 + W] = tile
            meta.append(dict(camera=cam["name"], x=x0, y=y0, w=W, h=H))
        c0 = time.perf_counter()
        robots, balls = BP.detect_tiles(img, meta, cmap)
        det_ms.append(1e3 * (time.perf_counter() - c0))
        for rid in w.ids:
            p, _ = w.robot_pose(rid)
            tot["robots"] += 1
            near = [r for r in robots if math.hypot(r["x"] - p[0], r["y"] - p[1]) < 0.1]
            if not near:
                misses.append(dict(scene=sc, robot=f"{rid[0]}{rid[1]}", pos=[round(p[0], 2), round(p[1], 2)], why="unseen"))
                continue
            r = min(near, key=lambda r: math.hypot(r["x"] - p[0], r["y"] - p[1]))
            tot["found"] += 1
            tot["team_ok"] += r["team"] == rid[0]
            pos_err.append(math.hypot(r["x"] - p[0], r["y"] - p[1]))
            if r["id"] == rid[1] and r["team"] == rid[0]:
                tot["id_ok"] += 1
                yaw_err.append(abs(BP.wrap(r["yaw"] - p[2])))
            else:
                misses.append(dict(scene=sc, robot=f"{rid[0]}{rid[1]}", pos=[round(p[0], 2), round(p[1], 2)],
                                   why=f"id {r['id']} team {r['team']}"))
        tot["ball"] += 1
        if balls:
            e = min(math.hypot(b["x"] - bx, b["y"] - by) for b in balls)
            ball_err.append(e)
            tot["ball_found"] += e < 0.05
    out = dict(division=a.division, tile=f"{W}x{H}", mm_per_px=round(1e3 * camera.metres_per_pixel(cams[0], 0.148), 2),
               scenes=a.scenes, **tot, id_rate=round(tot["id_ok"] / tot["robots"], 4),
               found_rate=round(tot["found"] / tot["robots"], 4), ball_rate=round(tot["ball_found"] / tot["ball"], 4),
               pos_err_med_mm=round(1e3 * float(np.median(pos_err)), 1) if pos_err else None,
               pos_err_p99_mm=round(1e3 * float(np.percentile(pos_err, 99)), 1) if pos_err else None,
               yaw_err_med_deg=round(math.degrees(float(np.median(yaw_err))), 2) if yaw_err else None,
               ball_err_med_mm=round(1e3 * float(np.median(ball_err)), 1) if ball_err else None,
               detect_ms_mean=round(float(np.mean(det_ms)), 1), misses=misses[:30])
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
