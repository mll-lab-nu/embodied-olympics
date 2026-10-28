"""The GPU training kit of Embodied Olympics (docs/gpu_training_kit.md): one GPU training setup for the Engineer
track that every sport may adopt. Three parts:

  * /opt/train in the seat image: a Python venv with PyTorch (CUDA 12 build), NVIDIA Warp, MuJoCo Warp, mjlab and
    rsl_rl, pinned (tools/images/train-kit: VERSIONS below, the full lock in requirements.txt). The same in both
    tiers (the tiers restrict resources, not methods): without a GPU, torch runs on the CPU and Warp's CPU device works
    but slowly.
  * the official twin (twin.py): a sport's match robot batched on the GPU with MuJoCo Warp, driven through the
    match's own execution chain (chain.py, read out of the robot library's controllers; model.py makes a sport's twin
    model one self-contained file); rl.py wraps it for rsl_rl,
    mjlab_compat.py gives mjlab the same chain as an actuator.
  * the parity test (parity.py): every adopting sport shows its twin agrees with its CPU match world, open loop and
    closed loop, within stated tolerances.

The import-order rule (_imports.py): torch and torch._dynamo before warp / mujoco_warp / mjlab, else a segfault. The
kit's modules that need the GPU stack import _imports first; chain.py and this package are numpy-only (CPU CI).
"""
from __future__ import annotations

KIT = "eai-train-kit"
KIT_IMAGE = "ghcr.io/mll-lab-nu/eai-train-kit:0.1.0"   # tools/images/train-kit (tools/build_images.sh train-kit)
KIT_VERSION = "0.1.0"
# the pinned stack (tools/images/train-kit/requirements.txt is the full lock; these are the ones that matter)
VERSIONS = {"python": "3.12.14", "torch": "2.14.1+cu126", "warp-lang": "1.17.0+cu12", "mujoco": "3.11.0",
            "mujoco-warp": "3.11.0", "mjlab": "1.6.0", "rsl-rl-lib": "5.4.2"}
MATCH_MUJOCO = "3.3.7"            # the match worlds' MuJoCo C (the CPU simulators); the kit's differs: parity.py
TRAIN_PYTHON = "/opt/train/bin/python"
LICENSES = {"torch": "BSD-3-Clause style (PyTorch; bundled third-party licenses)", "warp-lang": "Apache-2.0", "mujoco": "Apache-2.0", "mujoco-warp": "Apache-2.0",
            "mjlab": "Apache-2.0", "rsl-rl-lib": "BSD-3-Clause"}
