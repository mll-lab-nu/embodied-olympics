"""stuntcar replica stunts: a ROUGH preview with MuJoCo's own renderer (10-18; the user reviews this before any fine
render). Replays a recording of replica.py (qpos per control step) at 25 fps, 1280x720, from a chase camera and a side
camera; thrust plumes are drawn as translucent capsules along each nozzle's exhaust (length and width grow with the
thrust), the fan as a cyan sheet under the floor pan (opacity = downforce / 4,700 kg); a HUD shows time, height, g,
downforce, air used and a top-view nozzle map (lit = firing).

    MUJOCO_GL=egl python3 replica_render.py REC_DIR STUNT OUT_DIR [--cams chase,side] [--fps 25] [--every N]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mujoco  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import stunt as S  # noqa: E402

W, H = 1280, 720
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
TITLES = {"S1": "S1 wave wall: suction climb, upside down, back down (no jets)",
          "S2": "S2 wave wall: release at the top, turn upright, powered descent",
          "S3": "S3 over a truck: slow take-off, one roll, powered soft landing",
          "S3b": "S3b control: the same truck jump, short-burst ballistic flight",
          "S4": "S4 hop in place, roll, powered soft landing", "S5": "S5 rear-jet launch: 0-60 mph straight line",
          "S6": "S6 rear-jet boosted long jump: over a truck and two cars"}


def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except OSError:
        return ImageFont.load_default()


def smooth(x, k):
    """Centred moving average along axis 0 (edge-padded)."""
    if k <= 1:
        return x
    pad = np.concatenate([np.repeat(x[:1], k, 0), x, np.repeat(x[-1:], k, 0)], 0)
    c = np.cumsum(pad, 0)
    out = (c[2 * k:] - c[:-2 * k]) / (2 * k)
    return out[: len(x)]


def add_capsule(scn, a, b, width, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.array(a, float), np.array(b, float))
    g.rgba[:] = rgba
    scn.ngeom += 1


def add_box(scn, pos, mat, size, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.array(size, float), np.array(pos, float), np.asarray(mat, float).flatten(),
                        np.array(rgba, np.float32))
    scn.ngeom += 1


def hud(img, stunt, t, row, nozzle_on, air0):
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, W, 46], fill=(0, 0, 0, 150))
    d.text((18, 8), TITLES.get(stunt, stunt), font=font(24), fill=(255, 255, 255, 255))
    d.text((W - 300, 10), "rough preview (MuJoCo renderer)", font=font(18), fill=(255, 210, 120, 255))
    x0, y0 = 18, H - 150
    d.rounded_rectangle([x0 - 8, y0 - 8, x0 + 430, H - 14], 8, fill=(0, 0, 0, 150))
    f = font(19)
    lines = [f"t {t:5.2f} s     height {row['h']:5.2f} m  ({row['h'] / 0.3048:4.1f} ft)",
             f"G {row['g']:4.2f}      speed {row['v']:5.2f} m/s  {row['v'] * 2.237:5.1f} mph",
             f"suction {row['D']:5.0f} kg   fans {row['P']:5.1f} kW",
             f"gas used {air0 - row['air']:5.1f} kg   flight tank {row['airf']:5.1f} kg"]
    for i, s in enumerate(lines):
        d.text((x0, y0 + i * 31), s, font=f, fill=(235, 240, 245, 255))
    # nozzle map (top view, nose up): 4 corner circles, 2 front side dots, 4 rear dots
    cx, cy = W - 120, H - 95
    d.rounded_rectangle([cx - 70, cy - 85, cx + 70, H - 10], 8, fill=(0, 0, 0, 150))
    d.rounded_rectangle([cx - 28, cy - 58, cx + 28, cy + 58], 10, outline=(200, 200, 210, 255), width=2)
    pos = {"lift_fl": (-24, -38), "lift_fr": (24, -38), "lift_rl": (-24, 38), "lift_rr": (24, 38),
           "yaw_l": (-34, -52), "yaw_r": (34, -52), "main_l2": (-15, 62), "main_l1": (-5, 62), "main_r1": (5, 62),
           "main_r2": (15, 62)}
    for k, (nm, *_) in enumerate(S.NOZZLES):
        px, py = pos[nm]
        on = nozzle_on[k]
        col = (90, 200, 255, 255) if on > 0.05 else (90, 90, 100, 255)
        r = 9 if nm.startswith("lift") else 4
        d.ellipse([cx + px - r, cy + py - r, cx + px + r, cy + py + r], fill=col if on > 0.05 else None, outline=col, width=2)
        if nm.startswith("yaw") and on > 0.05:
            sx = -1 if nm == "yaw_l" else 1
            d.polygon([(cx + px, cy + py), (cx + px + sx * 30, cy + py - 10), (cx + px + sx * 30, cy + py + 10)],
                      fill=(90, 200, 255, int(80 + 150 * on)))
    d.text((cx - 56, H - 32), "nozzles (lit=on)", font=font(14), fill=(220, 220, 225, 255))


def cams_for(stunt, P):
    """Per-frame free cameras: (lookat[N,3], distance, azimuth, elevation) for 'chase' and 'side'."""
    look = smooth(P, 12).copy()
    look[:, 2] += 0.4
    if stunt in ("S1", "S2"):
        side_look = np.tile(np.array([[-5.0 if stunt == "S2" else 1.0, 0.0, 9.8]]), (len(P), 1))
        return dict(chase=(look, 17.0, 0.0, -14.0), side=(side_look, 43.0, 90.0, -3.0))   # inside the hall (walls at 45 m)
    if stunt in ("S5", "S6"):                          # fast along x: the side camera pans with the car
        side_look = np.stack([smooth(P, 15)[:, 0], np.zeros(len(P)), np.clip(smooth(P, 25)[:, 2], 1.0, 8) * 0.6 + 1.5], 1)
        return dict(chase=(look, 13.0 if stunt == "S5" else 16.0, 0.0, -9.0 if stunt == "S5" else -15.0),
                    side=(side_look, 22.0 if stunt == "S5" else 32.0, 90.0, -4.0))
    side_look = np.stack([smooth(P, 25)[:, 0] * 0.6 + 4.0, np.zeros(len(P)), np.clip(smooth(P, 25)[:, 2], 1.5, 8) * 0.5 + 2.0], 1)
    return dict(chase=(look, 16.0, 0.0, -17.0), side=(side_look, 30.0, 90.0, -5.0))


def render(rec_dir, stunt, out_dir, cams=("chase", "side"), fps=25, every=None):
    Z = np.load(os.path.join(rec_dir, f"{stunt}.npz"))
    meta = json.load(open(os.path.join(rec_dir, f"{stunt}_course.json")))
    course = meta["course"]
    m = S.compiled(course)
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    d = mujoco.MjData(m)
    bid = m.body("car").id
    every = every or int(round(1.0 / (fps * S.DT)))
    idx = np.arange(0, len(Z["t"]), every)
    P = Z["qpos"][:, 0:3]
    camdefs = cams_for(stunt, P)
    r = mujoco.Renderer(m, H, W)
    air0 = float(Z["air"][0])
    os.makedirs(out_dir, exist_ok=True)
    outs = []
    for cname in cams:
        look, dist, az, el = camdefs[cname]
        path = os.path.join(out_dir, f"{stunt}_{cname}.mp4")
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
                               "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
                               "-movflags", "+faststart", path], stdin=subprocess.PIPE)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        opt = mujoco.MjvOption()
        for i in idx:
            d.qpos[:] = Z["qpos"][i]
            mujoco.mj_forward(m, d)
            cam.lookat[:] = look[i]
            cam.distance, cam.azimuth, cam.elevation = dist, az, el
            r.update_scene(d, camera=cam, scene_option=opt)
            scn = r.scene
            R = d.xmat[bid].reshape(3, 3)
            o = d.xpos[bid]
            F = Z["F"][i]
            for k, (nm, pos, dr, Fn, _c) in enumerate(S.NOZZLES):
                f = F[k] / Fn
                if f < 0.03:
                    continue
                a = o + R @ np.array(pos)
                ex = -(R @ np.array(dr, float))
                if nm.startswith("main"):
                    # the rear bells: a long bright core, a wide outer plume and a chain of shock diamonds
                    L = 1.0 + 5.5 * f
                    add_capsule(scn, a, a + ex * L, 0.10 + 0.16 * f, (1.0, 0.72, 0.45, 0.20 + 0.25 * f))
                    add_capsule(scn, a, a + ex * L * 0.6, 0.05 + 0.07 * f, (1.0, 0.95, 0.85, 0.55 + 0.35 * f))
                    for j in range(1, 5):
                        c = a + ex * (0.45 * j * (0.6 + 0.6 * f))
                        add_capsule(scn, c - ex * 0.08, c + ex * 0.08, 0.07 + 0.05 * f, (1.0, 1.0, 0.9, 0.75 * f))
                    continue
                L = 0.35 + (2.6 if nm.startswith("lift") else 1.6) * f
                add_capsule(scn, a, a + ex * L, 0.05 + 0.10 * f, (0.80, 0.90, 1.0, 0.25 + 0.35 * f))
                add_capsule(scn, a, a + ex * L * 0.45, 0.03 + 0.05 * f, (1.0, 1.0, 1.0, 0.55 + 0.3 * f))
            D = float(Z["fan_D"][i]) / S.G
            if D > 20:
                add_box(scn, o + R @ np.array([0.0, 0.0, -0.33]), R, (2.05, 0.92, 0.012), (0.2, 0.95, 1.0, 0.10 + 0.55 * min(D / 4700, 1)))
            img = Image.fromarray(r.render())
            vel = Z["vel"][i]
            row = dict(h=float(P[i, 2] - P[0, 2]), g=float(Z["g"][i]), v=float(np.linalg.norm(vel)), vz=float(vel[2]), D=D,
                       P=float(Z["fan_P"][i]) / 1e3, air=float(Z["air"][i]), airf=float(Z["air_flight"][i]))
            hud(img, stunt, float(Z["t"][i]), row, F / np.array([n[3] for n in S.NOZZLES]), air0)
            ff.stdin.write(np.asarray(img.convert("RGB")).tobytes())
        ff.stdin.close()
        ff.wait()
        outs.append(path)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("stunt")
    ap.add_argument("out")
    ap.add_argument("--cams", default="chase,side")
    ap.add_argument("--fps", type=int, default=25)
    a = ap.parse_args()
    for p in render(a.rec, a.stunt, a.out, cams=tuple(a.cams.split(",")), fps=a.fps):
        print(p)


if __name__ == "__main__":
    main()
