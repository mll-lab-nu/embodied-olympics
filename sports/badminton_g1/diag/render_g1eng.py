"""G1ENG: a short clip of chosen points of a recorded in-process duel (diag/engdrill.py --record): the broadcast
camera, the receiving robot's left head camera beside it, and an overlay (the point, a label, the receiver's stroke
choices so far, how the point ended). Frames are PNGs; ffmpeg makes the mp4.

    MUJOCO_GL=osmesa python diag/render_g1eng.py MATCH.json FRAMES.npz OUT.mp4 "P:label" ["P:label" ...]
        [--every 2] [--pad-before 0.4] [--pad-after 0.8] [--title TEXT]
P is the point's index in MATCH.json's points_list (0-based).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SPORT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for _p in (SPORT, ROOT, os.path.join(ROOT, "framework")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import court as C  # noqa: E402
import scene as SC  # noqa: E402

BASE_NAME = {"fh": "forehand", "bh1": "backhand 1", "bh5": "backhand 5"}


def font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("match")
    ap.add_argument("frames")
    ap.add_argument("out")
    ap.add_argument("points", nargs="+")
    ap.add_argument("--every", type=int, default=2, help="every n-th recorded frame (recorded every 20 ms)")
    ap.add_argument("--pad-before", type=float, default=0.4)
    ap.add_argument("--pad-after", type=float, default=0.8)
    ap.add_argument("--title", default="")
    ap.add_argument("--scale", type=float, default=0.4)
    ap.add_argument("--slow", type=float, default=1.0, help="playback slower than real time by this factor")
    a = ap.parse_args()
    r = json.load(open(a.match))
    fr = np.load(a.frames)
    ks, qpos, sh, ptn = fr["k"], fr["qpos"], fr["sh"], fr["point"]
    court = C.Court(a.scale)
    wide = SC.Eyes(court, size=(960, 540))
    head = SC.Eyes(court, size=(480, 360))
    nq = qpos.shape[1] // 2
    names = ["A", "B"]
    pts = r["points_list"]
    shots = r.get("shots", [])
    choices = r.get("choices", {})
    big, small = font(24), font(18)
    tmp = tempfile.mkdtemp(prefix="g1eng_clip_")
    n = 0
    fps = 50.0 / a.every / a.slow
    for spec in a.points:
        pnum, label = spec.split(":", 1)
        pi = int(pnum)
        p = pts[pi]
        pshots = [s for s in shots if s["point"] == pi]
        k_end = int(p["step"])
        sel = np.nonzero(ptn == pi)[0]
        if not len(sel):
            continue
        k_first = int(pshots[0]["k"]) if pshots else int(ks[sel[0]])
        k0 = k_first - int(a.pad_before / 0.01)
        idx = [i for i in sel if k0 <= ks[i] <= k_end + int(a.pad_after / 0.01)][::a.every]
        srv = pshots[0]["side"] if pshots else 0
        rcv = 1 - srv
        ch = [c for c in choices.get(names[rcv], []) if isinstance(c[0], list) and c[0][0] == pi + 1]   # (the seat's point numbers are 1-based)
        for i in idx:
            k = int(ks[i])
            snap = {"qpos": [qpos[i, :nq].astype(float), qpos[i, nq:].astype(float)],
                    "sh": tuple(float(x) for x in sh[i, :3]), "shv": (0.0, 3.0, -1.0), "live": bool(sh[i, 3] > 0.5)}
            img = Image.fromarray(wide.broadcast(snap))
            hl = Image.fromarray(head.tile(snap, rcv, 0))
            canvas = Image.new("RGB", (1440, 540), (18, 18, 22))
            canvas.paste(img, (0, 0))
            canvas.paste(hl, (960, 0))
            d = ImageDraw.Draw(canvas, "RGBA")
            d.rectangle([0, 0, 960, 70], fill=(0, 0, 0, 150))
            d.text((14, 6), f"Point {pi + 1}  ·  {label}", font=big, fill=(255, 255, 255, 255))
            hits = [s for s in pshots if s["k"] <= k]
            line = f"hits {len(hits)}   receiver: {names[rcv]} ({'blue' if rcv == 0 else 'red'})"
            if k > k_end:
                line += "   ·   " + p["how"].split("(")[0][:60]
            d.text((14, 40), line, font=small, fill=(230, 230, 230, 255))
            d.text((972, 366), f"{names[rcv]}'s left head camera", font=small, fill=(230, 230, 230, 255))
            seen = [c for c in ch if c[1] is None or c[1] <= k]
            y = 396
            for c in seen[-5:]:
                what = "no stroke lands in yet" if c[2] is None else f"{BASE_NAME.get(c[2], c[2])}  time scale {c[3]}"
                d.text((972, y), f"choice: {what}  (step {c[1]})", font=small,
                       fill=(255, 220, 140, 255))
                y += 24
            title = a.title + (f"   ({1 / a.slow:g}x speed)" if a.slow != 1 else "")
            if title:
                d.text((14, 510), title, font=small, fill=(255, 255, 255, 220))
            canvas.save(os.path.join(tmp, f"f_{n:05d}.png"))
            n += 1
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-i", os.path.join(tmp, "f_%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", a.out], check=True)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    print(json.dumps({"out": a.out, "frames": n, "seconds": round(n / fps, 1)}))


if __name__ == "__main__":
    main()
