"""Stamp the 're-rendered for presentation' tag (render.presentation_label) on every PNG frame of a directory, in
place: used for path-traced frames rendered with decor (Blender writes them without the tag).

    python3 stamp.py <frame dir>
"""
import glob
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render import presentation_label  # noqa: E402

for p in sorted(glob.glob(os.path.join(sys.argv[1], "frame_*.png"))):
    presentation_label(Image.open(p).convert("RGB")).save(p)
