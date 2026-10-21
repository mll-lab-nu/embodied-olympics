"""kit.timeline: plans on the match's control-step timeline, as tabletennis's traj. Row i of a plan is the target
reached at the end of control step k0 + i (k0: the match's step of row 0, state.step; default: the step the plan
takes effect). Until k0 the current plan goes on; rows of steps already past are skipped; a plan of past steps only
is refused; a plan's servo gains (if it sets them) take effect at step k0 too. So a long motion sent in parts (one
request is at most 64 KiB) joins exactly, whenever the parts arrive.

  field()                      the optional `k0` of a plan command (a core.sport schema field)
  too_far(k0, now)             why a k0 is refused (more than AHEAD steps ahead), or None
  join(ahead, rows, delay, hold)  the rows to follow from now on: the current plan's, then the new one's
  stale(k0, n, now)            the refusal of a plan whose n rows are all past
  Plan                         one robot's plan: its rows on the timeline, the straight line between them (the
                               servo's reference and its speed, as kit.bodies.reference), joined by join(); the
                               gains its plans set, each from its plan's k0 (gains_at)

The G1 sports' low levels share it (throwing, beach volleyball, field hockey); core may adopt it as a common rule.
"""
from __future__ import annotations

import numpy as np

from kit.bodies import RATE_HZ

AHEAD = 1000                      # a plan's k0 is at most this many control steps ahead


def field() -> dict:
    """The optional `k0` of a plan command."""
    return {"type": "integer", "min": 0, "optional": True,
            "doc": f"optional: the match's control step (state.step) of row 0, at most {AHEAD} ahead (default: the "
                   "step the plan takes effect); until then the current plan goes on, rows of steps already past are "
                   "skipped"}


def too_far(k0: int, now: int) -> str | None:
    return f"k0 is at most {AHEAD} steps ahead of this step ({now})" if k0 > now + AHEAD else None


def join(ahead, rows, delay: int, hold) -> np.ndarray | None:
    """The rows to follow from the next control step on: `ahead` (the current plan's rows still to come) for `delay`
    steps, then `rows` (k0 = the next step + delay); where `ahead` ends first, `hold` (the target in force) fills the
    gap; rows of steps already past (delay < 0) are skipped. None if every row of `rows` is past."""
    rows = np.asarray(rows, float)
    if delay + len(rows) <= 0:
        return None
    head = np.asarray(ahead, float).reshape(-1, rows.shape[1])[:max(0, delay)]
    fill = np.repeat([head[-1] if len(head) else np.asarray(hold, float)], max(0, delay) - len(head), axis=0)
    return np.vstack([head, fill, rows[max(0, -delay):]])


def stale(k0: int, n: int, now: int) -> str:
    return f"stale: the plan's last row was for step {k0 + n - 1}; this is step {now}; the current plan goes on"


class Plan:
    """One robot's plan: row j is the target at the end of control step k0 + j; in between the target follows the
    straight line from the one before (the first `held` columns, commands rather than servo targets, hold their row
    through its step instead); after the last row it holds."""

    def __init__(self, target, held: int = 0):
        self.held = held
        self.reset(target)

    def reset(self, target) -> None:
        """No plan: `target` holds."""
        self.k0, self.start = 0, np.array(target, float)
        self.rows = np.zeros((0, len(self.start)))
        self.gains: list = []                 # (control step, gains) of the plans to come

    def at(self, k: int, f: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """(target, its speed per second) a fraction f of the way through control step k (f >= 1: a later step)."""
        whole = int(f)
        j, f = k - self.k0 + whole, f - whole
        if j < 0 or not len(self.rows):
            return self.start.copy(), np.zeros(len(self.start))
        if j >= len(self.rows):
            return self.rows[-1].copy(), np.zeros(len(self.start))
        a, b = self.start if j == 0 else self.rows[j - 1], self.rows[j]
        q, dq = a + f * (b - a), (b - a) * RATE_HZ
        q[:self.held], dq[:self.held] = b[:self.held], 0.0
        return q, dq

    def ended(self, k: int) -> bool:
        """Has the plan ended (its last row reached) by the start of control step k?"""
        return k - self.k0 >= len(self.rows)

    def set(self, k: int, rows, delay: int = 0, gains=None) -> bool:
        """From control step k (the next one) on: the current plan's rows for `delay` steps, then `rows` (k0 = k +
        delay; join()); False (the current plan goes on) if every row is past. The line starts where the target
        stands at k, so a plan sent in parts joins exactly. `gains` (anything: the servo's) take effect at the start
        of step max(k, k0) (gains_at); those of the plans whose rows these replace never do."""
        last = self.rows[-1] if len(self.rows) else self.start
        joined = join(self.rows[max(0, k - self.k0):], rows, delay, last)
        if joined is None:
            return False
        self.start, self.k0, self.rows = self.at(k)[0], k, joined
        start = k + max(0, delay)
        self.gains = [g for g in self.gains if g[0] < start] + ([(start, gains)] if gains is not None else [])
        return True

    def gains_at(self, k: int):
        """The gains that take effect at the start of control step k (the latest of those due by then), or None."""
        due = [g for s, g in self.gains if s <= k]
        self.gains = [x for x in self.gains if x[0] > k]
        return due[-1] if due else None
