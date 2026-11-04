"""G1PPTWIN: export an rsl_rl checkpoint of diag/pptwin_train.py (model_<it>.pt) as the numpy policy twinstroke.MLP runs
(the observation normaliser and the actor's linear layers; float32, compressed).

    /opt/train/bin/python diag/pptwin_export.py model_757.pt OUT.npz [--label TEXT]
"""
import json
import sys

import numpy as np
import torch

src, dst = sys.argv[1], sys.argv[2]
label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else src
d = torch.load(src, map_location="cpu", weights_only=False)
a = d["actor_state_dict"]
out = {"norm_mean": a["obs_normalizer._mean"].squeeze(0).numpy().astype(np.float32),
       "norm_std": a["obs_normalizer._std"].squeeze(0).numpy().astype(np.float32), "norm_eps": np.array(0.01)}
i = 0
for k in sorted((k for k in a if k.startswith("mlp.") and k.endswith(".weight")), key=lambda k: int(k.split(".")[1])):
    out[f"W{i}"] = a[k].numpy().astype(np.float32)
    out[f"b{i}"] = a[k[:-6] + "bias"].numpy().astype(np.float32)
    i += 1
out["meta"] = np.array(json.dumps({"schema": "g1twinstroke/1", "obs_dim": int(out["W0"].shape[1]),
                                   "act_dim": int(out[f"W{i - 1}"].shape[0]), "checkpoint": label, "iter": d.get("iter"),
                                   "trainer": "diag/pptwin_train.py"}))
np.savez_compressed(dst, **out)
print(json.dumps({"out": dst, "layers": i, "iter": d.get("iter")}))
