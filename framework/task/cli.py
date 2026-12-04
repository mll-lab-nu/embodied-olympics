"""`eo images ...`: the user-facing image names (framework/task/image_names.py)."""
from __future__ import annotations

import argparse


def _images(a) -> int:
    from . import image_names  # noqa: PLC0415
    return image_names.main(["--help"] if a.help else list(a.args))


def register(sub) -> None:
    p = sub.add_parser("images", help="pull a sport's images by their Embodied Olympics names (list | pull SPORT|"
                       "--task ID|all [--dry-run])", add_help=False)
    p.add_argument("-h", "--help", action="store_true")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p.set_defaults(f=_images)
