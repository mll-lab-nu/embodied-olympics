"""The safe import order of the GPU training kit (/opt/train): PyTorch and its compiler stack first, then NVIDIA Warp,
MuJoCo Warp and mjlab. Importing warp / mujoco_warp / mjlab before `torch._dynamo` (torch's Triton bindings) loads two
copies of the CUDA / LLVM runtime symbols in the wrong order and the process dies with a segmentation fault at import
or at the first kernel launch (seen 2026-10-23 in a GPU-tier seat: "import mjlab" first, then torch -> SIGSEGV).

Every entry point of the kit imports this module first, so `import bodies.gpu.twin` (or `from bodies.gpu import ...`)
is safe whatever the caller imported before, except when the caller already imported warp / mujoco_warp / mjlab
before torch: then this module warns (it cannot undo an import).

    import bodies.gpu._imports          # or simply: import torch, torch._dynamo  as the first lines of your program
"""
from __future__ import annotations

import sys
import warnings

_LATE = [m for m in ("warp", "mujoco_warp", "mjlab") if m in sys.modules and "torch" not in sys.modules]

import torch  # noqa: E402,F401  (first: the kit's import-order rule)
import torch._dynamo  # noqa: E402,F401  (torch's Triton bindings before any Warp module)

if _LATE:
    warnings.warn(f"{', '.join(_LATE)} imported before torch: the GPU kit's import order is torch, torch._dynamo, then "
                  "warp / mujoco_warp / mjlab (a different order can segfault); import torch first", RuntimeWarning,
                  stacklevel=2)

import warp as wp  # noqa: E402

if hasattr(wp, "LOG_WARNING"):
    wp.config.log_level = wp.LOG_WARNING
else:
    wp.config.quiet = True
import mujoco  # noqa: E402,F401
import mujoco_warp  # noqa: E402,F401

ORDER = ("torch", "torch._dynamo", "warp", "mujoco", "mujoco_warp", "mjlab")
