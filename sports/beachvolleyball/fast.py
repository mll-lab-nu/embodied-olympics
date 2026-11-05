"""Step 4's fast mode (docs/ARCHITECTURE.md §7, step 4: the large samples on true perception, without rendering): a
player built on the reference player sees the ball where it truly is and the true wind instead of reading them from
the camera images. In this process only: it reads the match's world (`world`, a callable set by the caller)."""
from __future__ import annotations

import numpy as np

EYES = (np.array([0.0, -6.0, 3.0]), np.array([0.0, 6.0, 3.0]))   # two points the ball is seen from (exact rays)
KNOWN = 10 ** 6                                                   # windsock reads: the wind is known at once


def truth(cls):
    """cls (builtin_players.Reference or a player built on it) seeing the true ball and wind."""
    class Truth(cls):
        world = None

        def see(self, view, st, t):
            W = self.world()
            wind = np.array([float(W.wind[0]), float(W.wind[1]), 0.0])
            self.sock_wind, self.flight.wind = wind, wind
            self.wind.used = self.wind.heads = KNOWN
            if W.ball.held is None:
                p = np.asarray(W.ball.p, float)
                rays = [(o, (p - o) / np.linalg.norm(p - o)) for o in EYES]
                self.track.add(t, rays, self.expect if self.expect and abs(t - self.expect[0]) < 0.3 else None)

    Truth.__name__ = Truth.__qualname__ = "Truth" + cls.__name__
    return Truth
