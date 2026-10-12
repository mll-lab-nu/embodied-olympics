"""beach volleyball's boundary baseline (robot and mode rule 5): the toolkit used without developing the hit. The IK
library puts the palm at p with its normal along n (the toolkit's robot model, its Jacobians) and the arms go there
and stop: no stroke, so the palm meets p standing still instead of moving at `speed` along n. Its API-test success
rate must stay about 0 (sport.toml [modes.low] thresholds boundary_max)."""

import sys
from pathlib import Path

ROOT = Path("/opt/ro")
if not ROOT.is_dir():                                       # (outside the seat: the repository's own files)
    ROOT = Path(__file__).resolve().parents[2] / "seat"
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
else:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from bodies.control.kinematics import Kinematics  # noqa: E402

DT, BOTH = 0.01, 0.08
ARM = slice(15, 29)
_S: dict = {}


def hit(in_s, arm, p, n, speed, *, state, spec):
    if "K" not in _S:
        _S["K"] = Kinematics(ROOT / "g1_robot_only.xml")
    K = _S["K"]
    J = spec["robot"]["joints"]
    lo, hi = np.array([j["range"][0] for j in J]), np.array([j["range"][1] for j in J])
    vmax = np.array([j["speed_rad_s"] for j in J])
    q = np.asarray(state["joints"], float).copy()
    q[ARM] = state["arm_targets"]
    base, quat = np.array([state["x"], state["y"], 0.75]), np.asarray(state["pelvis_quat"], float)
    K.set_state(base, quat, q)
    base[2] += state["z"] - K.body_pose("torso_link")[0][2]
    n = np.asarray(n, float) / np.linalg.norm(n)
    lat = np.cross([0.0, 0.0, 1.0], n)
    lat = lat / max(np.linalg.norm(lat), 1e-9)
    sides = {"left": [1.0], "right": [-1.0], "both": [1.0, -1.0]}[arm]
    targets = [{"site": f"{'left' if s > 0 else 'right'}_palm",
                "pos": np.asarray(p, float) + s * BOTH * lat * (len(sides) == 2)} for s in sides]
    q, _ = K.solve(targets, base, quat, q, joints=K.groups["arms"], iters=40)        # the position only
    a0, a1 = np.asarray(state["arm_targets"], float), q[ARM]
    k = max(1, int(round(in_s / DT)))
    rows = [a0 + (a1 - a0) * (10 * s**3 - 15 * s**4 + 6 * s**5) for s in np.arange(1, k + 1) / k]   # arrive, stop
    rows = np.clip(np.array(rows), lo[ARM], hi[ARM])
    rates = np.clip(np.diff(np.vstack([a0, rows]), axis=0) / DT, -vmax[ARM], vmax[ARM])
    return {"type": "plan", "groups": ["arms"], "q": np.round(rows, 6).tolist(), "qd": np.round(rates, 4).tolist(),
            "kp": 400.0, "kd": 10.0}
