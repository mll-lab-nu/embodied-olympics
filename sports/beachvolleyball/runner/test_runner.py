"""The runner's numpy port and a short run in the match's stack.

    python -m pytest sports/beachvolleyball/runner/test_runner.py -q
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from runner.runner import Runner  # noqa: E402


def test_parity_with_torch():
    assert Runner().parity() < 1e-5


def test_api_shapes_and_cap():
    pol = Runner(cap=(2.0, 0.8, 0.5, 1.57))
    q = np.r_[pol.default_all]
    t = pol.step((1.0, 0.0, 0.0, 0.0), np.zeros(3), q, np.zeros(29), (5.0, -3.0, 9.0))
    assert t.shape == (12,) and np.all(np.isfinite(t))
    assert np.allclose(pol.hist[2][-1][:3], [2.0, -0.5, 1.57])  # the command clipped to the cap
    if pol.height_nominal is not None:                          # weights with a height input: the nominal height
        assert np.isclose(pol.hist[2][-1][3], pol.height_nominal)
    n = pol.state().size
    pol.reset()
    assert pol.state().size == n


def test_stands_and_runs_in_the_match_stack():
    from runner import validate as V
    s = V.Sim("runner", seed=0, accel=(3.0, 3.0, 6.0))
    assert s.run(2.0, lambda t: (0.0, 0.0, 0.0)) is None
    assert s.run(4.0, lambda t: (2.0, 0.0, 0.0)) is None
    vx = np.array(s.log)[-100:, 5].mean()
    assert vx > 1.6, vx
    assert not math.isnan(vx)


def test_crouches_in_the_match_stack():
    if Runner().height_nominal is None:                         # weights without a height input
        return
    from runner import validate as V
    s = V.Sim("runner", seed=0, accel=(3.0, 3.0, 6.0))
    assert s.pol.set_height(0.60) == 0.60
    assert s.run(4.0, lambda t: (0.0, 0.0, 0.0)) is None
    z = np.array(s.log)[-100:, 3].mean()
    assert abs(z - 0.60) < 0.04, z
