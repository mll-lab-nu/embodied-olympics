"""The joint-layer reference's canned strokes (builtin_players.CANNED): a forehand lift and the serve, planned once by
the platform's act on a robot standing at its spot, as the arms' rows every 10 ms (rounded), with the contact row.

    python diag/canned.py   -> prints the table for builtin_players.py
"""
import json
import sys

import numpy as np

sys.path.insert(0, "diag")
import act as ACT  # noqa: E402
import court as C  # noqa: E402
import gate  # noqa: E402
import match as M  # noqa: E402
import plan as PL  # noqa: E402
import world as W  # noqa: E402

spec = M.robot_spec()
body = PL.Body(spec)
out = {}
# the serve repertoire's first right-court serve: a forehand at shoulder height beside the robot (also its return)
for name, rel, n, vel in (("forehand", (0.7, 0.1, 1.1), (-0.2286, 0.52525, 0.81967), (-1.5687, 3.6042, 3.1015)),):
    w = gate.settled(spec, C.COURT.spot(True))
    base = w.ground_xy()
    n = np.array(n) / np.linalg.norm(n)
    a = {"t": 0.8, "pos": [base[0] + rel[0], base[1] + rel[1], rel[2]], "normal": n.tolist(),
         "vel": list(vel), "base": base.tolist()}
    got = ACT.lower(w.copy(), body, a, None)
    assert got["status"] == "ok", got
    arms = next(c for c in got["stroke"]["cmds"] if c["type"] == "plan")
    q = np.asarray(arms["q"])
    out[name] = {"rel": list(rel), "start_rel_steps": arms["rel"], "contact_step": int(round(0.8 / W.DT)),
                 "q": np.round(q, 3).tolist(), "preview": got["info"]}
    print(name, got["info"]["preview_miss"], len(q), file=sys.stderr)
print(json.dumps({k: {kk: v[kk] for kk in ("rel", "start_rel_steps", "contact_step", "q")} for k, v in out.items()},
                 separators=(",", ":")))
