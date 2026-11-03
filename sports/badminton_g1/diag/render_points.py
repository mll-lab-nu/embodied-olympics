"""Render chosen points of a recorded in-process match (screen/qualify.py with QUAL_RECORD) from the broadcast camera
(scene.py: side and high) or a free camera over a corner (--azimuth: both robots' lateral steps in view), with an overlay: the point, its label, the hits so far, the
defending robot's lateral speed (the robot the shuttle is coming to; its own frame's x, from its pelvis).

    MUJOCO_GL=osmesa python diag/render_points.py MATCH.json FRAMES.npz OUT_DIR "P:label" ["P:label" ...]
        [--scale 0.4] [--size 960x540] [--every 1] [--pad-before 0.6] [--pad-after 0.8]
Writes OUT_DIR/f_00000.png ... (one per recorded frame, 20 ms apart) and OUT_DIR/index.json (the frame ranges).
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import court as C  # noqa: E402
import scene as SC  # noqa: E402


def font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("match")
    ap.add_argument("frames")
    ap.add_argument("out")
    ap.add_argument("points", nargs="+")
    ap.add_argument("--scale", type=float, default=0.4)
    ap.add_argument("--size", default="960x540")
    ap.add_argument("--pad-before", type=float, default=0.6)
    ap.add_argument("--pad-after", type=float, default=0.8)
    ap.add_argument("--title", default="")
    ap.add_argument("--azimuth", type=float, default=None, help="a free camera instead of the broadcast one")
    ap.add_argument("--elevation", type=float, default=-38.0)
    ap.add_argument("--distance", type=float, default=7.0)
    a = ap.parse_args()
    r = json.load(open(a.match))
    fr = np.load(a.frames)
    ks, qpos, sh, ptn = fr["k"], fr["qpos"], fr["sh"], fr["point"]
    W_, H_ = (int(x) for x in a.size.split("x"))
    court = C.Court(a.scale)
    eyes = SC.Eyes(court, size=(W_, H_))
    nq = qpos.shape[1] // 2
    cam = None
    if a.azimuth is not None:
        import mujoco
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = (0.0, 0.0, 0.7)
        cam.distance, cam.azimuth, cam.elevation = a.distance, a.azimuth, a.elevation
    shots = r["shots"]
    big, small = font(26), font(20)
    os.makedirs(a.out, exist_ok=True)
    index, n = [], 0
    for spec in a.points:
        pnum, label = spec.split(":", 1)
        pi = int(pnum)
        p = r["points"][pi]
        sel = np.nonzero(ptn == pi)[0]
        if not len(sel):
            continue
        pshots = [s for s in shots if s["point"] == pi]
        k_end = int(p["step"])
        k_first = int(pshots[0]["k"]) if pshots else int(ks[sel[-1]])
        k0 = max(int(ks[sel[0]]), k_first - int(a.pad_before / 0.01) - 40)
        idx = [i for i in sel if k0 <= ks[i] <= k_end + int(a.pad_after / 0.01)]
        start = n
        for i in idx:
            k = int(ks[i])
            snap = {"k": k, "qpos": [qpos[i, :nq].astype(float), qpos[i, nq:].astype(float)],
                    "sh": tuple(float(x) for x in sh[i, :3]), "shv": (0.0, 3.0, -1.0), "live": bool(sh[i, 3] > 0.5)}
            if a.azimuth is None:
                img = Image.fromarray(eyes.broadcast(snap))
            else:                                       # a free camera over a corner: lateral and depth both seen
                eyes.set(snap)
                eyes.r.update_scene(eyes.d, camera=cam)
                img = Image.fromarray(eyes.r.render().copy())
            hits = [s for s in pshots if s["k"] <= k]
            defender = None if not hits else 1 - hits[-1]["side"]
            vlat = None
            if defender is not None and i > 0 and i < len(ks) - 1:
                off = defender * nq
                x1, x0 = qpos[i + 1, off], qpos[i - 1, off]
                vlat = abs(float(x1 - x0)) / ((ks[i + 1] - ks[i - 1]) * 0.01)
            d = ImageDraw.Draw(img, "RGBA")
            d.rectangle([0, 0, W_, 74], fill=(0, 0, 0, 150))
            d.text((16, 8), f"Point {pi + 1}  ·  {label}", font=big, fill=(255, 255, 255, 255))
            line = f"hits {len(hits)}"
            if defender is not None:
                who = "A (blue)" if defender == 0 else "B (red)"
                line += f"   ·   defender: {who}, pelvis lateral speed {vlat:.2f} m/s" if vlat is not None else ""
            if k > k_end:
                line += f"   ·   {p['how'].split(':')[0].replace('_', ' ')}"
            d.text((16, 42), line, font=small, fill=(230, 230, 230, 255))
            if a.title:
                d.text((W_ - 16 - d.textlength(a.title, font=small), H_ - 32), a.title, font=small,
                       fill=(255, 255, 255, 230))
            img.save(os.path.join(a.out, f"f_{n:05d}.png"))
            n += 1
        index.append({"point": pi, "label": label, "frames": [start, n], "how": p["how"], "hits": len(pshots)})
    json.dump(index, open(os.path.join(a.out, "index.json"), "w"), indent=1)
    print(json.dumps(index))


if __name__ == "__main__":
    main()
