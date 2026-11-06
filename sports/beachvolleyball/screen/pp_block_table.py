"""pp_block_table.py [JOBS]: the practice player's block postures (practice_player/pp_block_postures.npz,
strong.BLOCK_TABLE): for each arm, each normal of strong.face_normals (heading 0) and each lean 0, LEAN_STEP, ...
LEAN[1], strong.block_posture from strong.stance_arms, as ref_block_stance would find it (task 61: found during a
decision a block's search took up to 0.4 s at 1x on g4, a call late; looked up it takes none). JOBS processes (4)."""
from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "framework"), str(HERE), str(HERE / "practice_player")]

import strong  # noqa: E402
from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

ARMS = ("left", "right")
BODY = None


def make_body():
    plugin = str(HERE / "plugin.py")
    cfg = MatchConfig(sport="beachvolleyball", format="match", seats=("A",), seed=1, first="A", action_level="low",
                      level=1)
    return strong.Body(local.seat_spec(load_plugin(plugin), cfg, "A", plugin=plugin)["robot"])


def init():
    global BODY
    BODY = make_body()


def job(args):
    arm, il = args
    N, a = strong.face_normals(0.0, arm)
    lean = il * strong.LEAN_STEP
    out = []
    for n, az_rel in zip(N, a):
        _, R = strong.stance_frame(n, arm, float(az_rel), lean)
        out.append(strong.block_posture(BODY, arm, R.T @ n, strong.stance_arms(BODY)))
    return arm, il, out


def main():
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    n_lean = int(round(strong.LEAN[1] / strong.LEAN_STEP)) + 1
    rows = len(strong.FACE_AZ) * len(strong.BLOCK_ELEV)
    q, ok = np.zeros((2, rows, n_lean, 7)), np.zeros((2, rows, n_lean), bool)
    with mp.Pool(jobs, initializer=init) as pool:
        for arm, il, out in pool.imap_unordered(job, [(a, i) for a in ARMS for i in range(n_lean)]):
            for r, x in enumerate(out):
                if x is not None:
                    q[ARMS.index(arm), r, il], ok[ARMS.index(arm), r, il] = x, True
    np.savez_compressed(strong.BLOCK_TABLE, q=q, ok=ok, body=strong.body_key(make_body()))
    print(f"{strong.BLOCK_TABLE.name}: {ok.sum()} of {ok.size} postures found ({rows} normals x {n_lean} leans x 2 arms)")


if __name__ == "__main__":
    main()
