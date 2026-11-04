"""baseball's receiver (receiving.py: catch_throw, its IK table receiver.npz, its flight prediction). Run alone:
PYTHONPATH=framework python -m pytest sports/baseball/tests/test_receiving.py."""
import math
import sys
from pathlib import Path

import numpy as np

from core.episode import load_plugin

HERE = Path(__file__).resolve().parents[1]
load_plugin(str(HERE / "plugin.py"))
sys.path.insert(0, str(HERE / "screen"))

import receiving as RV  # noqa: E402
import robots as R  # noqa: E402
from world import DT, World  # noqa: E402


def test_predict_follows_the_world_ball_through_a_hop():
    """receiving.predict (drag, lift, the spin decaying, the turf's hop: HOP) against the world's ball: within 1.5 cm
    before the hop and 12 cm 0.4 s after it, the world's step's own errors (measured 2026-11-01, 2 ms; 1 ms in
    brackets): before the hop MuJoCo's semi-implicit Euler puts a flying ball h g t / 2 off its exact flight (this
    1.2 s flight: 11.8 mm (5.9) off predict at h = 0.2 ms; predict at the test's 5 ms 1.1 mm off it): 10.8 mm here
    (4.9); after it the hop's outcome turns with where the contact falls on the physics steps (a landing started
    tenths of a step apart: vz' sd 0.08-0.15 m/s (0.03-0.07), vh' up to 0.07, as HOP's residuals' rms 0.128 / 0.067
    (0.064 / 0.046)), 0.4 s on about 2 sd: 9.7 cm here (2.7)."""
    w = World(2, looks=False)
    w.place(R.BATTER, -20.0, 15.0, 0.0)
    w.place(R.PITCHER, -20.0, -15.0, 0.0)
    w.settle()
    p, v, spin = np.array([0.0, 0.0, 1.0]), 10.5 * np.array([math.cos(0.5), 0.0, math.sin(0.5)]), (0.0, -15.0, 5.0)
    w.put_ball(p, v, spin)
    tr = RV.predict(p, v, spin, t_max=2.5, h=0.005)
    hop = float(tr[np.argmax(tr[:, 4] > 0), 0])
    P = []
    for _ in range(int((hop + 0.4) / DT)):
        w.step()
        P.append((w.k * DT, *w.ball_pos()))
    P = np.array(P)
    at = lambda t: np.array([np.interp(t, tr[:, 0], tr[:, c]) for c in (1, 2, 3)])   # noqa: E731
    pre = max(np.linalg.norm(P[j, 1:] - at(P[j, 0])) for j in range(len(P)) if P[j, 0] < hop - 0.02)
    post = np.linalg.norm(P[-1, 1:] - at(P[-1, 0]))
    assert pre < 0.015 and post < 0.12, (pre, post)


def test_table_pose_puts_the_pocket_on_its_point():
    """The IK table's blended poses (Table.lookup, corrected by one linear step: Models.correct) put the pocket within
    MISS_OK of points between its voxels (forward kinematics, the pelvis at the origin), for every stance; the table covers the standing receiver's glove from knee
    to head height ahead of it."""
    T, M = RV.table_data(), RV.models()
    g = np.random.default_rng(0)
    for s, si in ((s, T.stances.index(s)) for s in RV.STANCES):
        misses = []
        while len(misses) < 40:
            L = g.uniform([0.1, -0.1, -0.3], [0.5, 0.6, 0.6])
            f = int(g.integers(len(T.faces)))
            if not T.reach(L, si, [f])[0]:
                continue
            q10 = T.lookup(L, f, si)
            base = (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
            q = M.correct(*base, np.r_[RV.STANCES[s], q10, R.READY[R.PITCHER][10:]], L)   # as at play: one step
            p, n = M.pocket(*base, q)
            misses.append(float(np.linalg.norm(p - L)))
        assert np.percentile(misses, 90) <= RV.MISS_OK, (s, np.round(np.percentile(misses, [50, 90, 100]), 4))
    stand = T.stances.index("stand")
    for z in (-0.25, 0.0, 0.3, 0.6):                    # pelvis-relative heights 0.5-1.35 m standing
        assert T.reach(np.array([[0.35, 0.2, z]]), stand)[0], z


def test_catches_a_throw_in_the_air_and_on_the_hop():
    """catch_throw at first base on FALCON (the players' upper bound, its legs held): a high throw in the air and a
    long hop (screen/receive.py launches, seeds 22 and 72) are caught and held, a foot on the bag, the receiver up,
    each step's planning under 50 ms of CPU time (screen/receive.py times it by thread_time: a loaded node's waits do
    not count). (Seed 28's long hop, caught at 10 ms, touches the glove and drops at 20 ms; of seeds 20-100's balls
    in reach 48 of 60 are held at 20 ms, 49 of 57 at 10 ms, 11-03.)"""
    import receive as SCR
    for seed in (22, 72):
        out = SCR.launch_trial("first", "falcon", seed)
        assert out["reach15"] and out["held"] and out["bag_catch"] and out["bag_end"] and not out["fell"], out
        assert out["step_ms"] < 50.0, out["step_ms"]
