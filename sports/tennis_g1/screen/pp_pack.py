"""Packs the practice player's network file (tennis_g1-9; screen/: a development tool, never in a task's simulator):
practice_player/strong_nets.npz and practice_player/strong.json from the trained controllers (trained/weights.toml:
the BOSS's networks, rally_c8 + serve_s1c2 (rally_f3 until tennis_g1-9), and ATHLETE's m14_11 metadata,
trained/meta.json).

The practice player is the same program as the official level 4 (the owner's decision of 2026-11-04, as soccer_ssl's
practice player is TIGERs Sumatra, its level 4): the same rally and serve networks, but in a file of its own (the arrays
under their own keys, compressed) and run by its own code (practice_player/strong.py), so that its directory holds no
official file and imports no official module (framework/task/practice.py). The arrays are copied value for value:
its forward pass is the BOSS's bit for bit (tests/test_npc.py checks it).

    python3 sports/tennis_g1/screen/pp_pack.py          (repository root; numpy; writes the two files, prints sha256)
"""
from __future__ import annotations

import hashlib
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

SPORT = Path(__file__).resolve().parents[1]
TRAINED = SPORT / "trained"
OUT = SPORT / "practice_player"
NETS = {"rally": "rally_c8", "serve": "serve_s1c2"}      # the BOSS's (sim/platform_side.py LEVELS[4])


def weights_file(wid: str) -> Path:
    man = tomllib.loads((TRAINED / "weights.toml").read_text())
    for w in man["weights"]:
        if w["id"] == wid:
            p = TRAINED / w["file"]
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != w["sha256"]:
                raise SystemExit(f"{p}: sha256 {got} != the manifest's {w['sha256']}")
            return p
    raise SystemExit(f"no weights {wid!r} in trained/weights.toml")


def main() -> int:
    arrays = {}
    for role, wid in NETS.items():
        with np.load(weights_file(wid), allow_pickle=False) as z:
            for k in z.files:
                arrays[f"{role}__{k}"] = np.asarray(z[k])
    np.savez_compressed(OUT / "strong_nets.npz", **arrays)
    meta = json.loads((TRAINED / "meta.json").read_text())
    conf = {"what": "tennis_g1's practice player (practice_player/strong.py): the joint order, default pose, action "
                    "scale and PD gains of its networks (ATHLETE's m14_11 metadata) and its networks' roles in "
                    "strong_nets.npz",
            "nets": {role: {"role": role, "from": wid} for role, wid in NETS.items()},
            "joints": meta["joint_names"], "q0": meta["default_joint_pos"], "scale": meta["action_scale"],
            "kp": meta["joint_stiffness"], "kd": meta["joint_damping"]}
    (OUT / "strong.json").write_text(json.dumps(conf, indent=1) + "\n")
    for f in ("strong_nets.npz", "strong.json"):
        print(f, hashlib.sha256((OUT / f).read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
