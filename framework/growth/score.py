"""The growth re-test's scores (framework/growth): one number per (checkpoint, opponent, seed), its seed-bootstrap
95 % interval and the paired differences between checkpoints.

Duel (the frozen program against a fixed opponent): the SCORE SHARE of the program's side in [0, 1],
    own / (own + opponent)          goals (soccer), points (football), rally points (badminton) ...
    0.5 when both are 0 (an even match: no score either side)
so 0.5 = even, 1 = the opponent never scored, 0 = the program never scored. One share per seed (one match).
Solo (the frozen program alone on a fixed seed / track): the RATIO to the sport's reference program on the same unit,
    program / reference              direction "higher" (a points total: the reference's points = 1.0)
    reference / program              direction "lower"  (a time: faster than the reference > 1.0)
with the sport's `dnf` value (default 0) for a unit the program did not finish, and the unit left out (counted) when
the reference itself has no score there.

Intervals: the percentile bootstrap over seeds (B resamples, a fixed generator seed, so a report is reproducible).
Over several opponents the seeds are resampled jointly (the same seed draw for every opponent: a seed is one world
layout for all of them). A paired difference between two checkpoints uses only the seeds both have.
Pure python (no numpy): the coordinator's machines and the tests need nothing installed.
"""
from __future__ import annotations

import random
from statistics import mean

B = 4000
RNG_SEED = 20261104


def share(own, other) -> float | None:
    """The score share of the side with `own` against `other` (numbers); 0.5 when both are 0."""
    if not isinstance(own, (int, float)) or not isinstance(other, (int, float)):
        return None
    own, other = float(own), float(other)
    if own < 0 or other < 0:                      # a signed margin is not a score: no share
        return None
    tot = own + other
    return 0.5 if tot == 0 else own / tot


def ratio(prog, ref, direction: str = "higher", dnf: float = 0.0) -> float | None:
    """The program's score relative to the reference's on one unit (1.0 = the reference); None when the reference
    has no usable score. prog None = the program did not finish (dnf)."""
    if not isinstance(ref, (int, float)) or ref <= 0:
        return None
    if prog is None or not isinstance(prog, (int, float)):
        return float(dnf)
    if direction == "lower":
        return float(ref) / float(prog) if prog > 0 else None
    return float(prog) / float(ref)


def _pct(xs: list, q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def boot(values: dict, b: int = B, seed: int = RNG_SEED) -> dict:
    """values {unit: number}: mean, 95 % percentile-bootstrap interval over units, n. n < 2: no interval."""
    ks = sorted(values, key=str)
    xs = [float(values[k]) for k in ks]
    if not xs:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    m = mean(xs)
    if len(xs) < 2:
        return {"mean": m, "lo": None, "hi": None, "n": len(xs)}
    rnd = random.Random(seed)
    ms = [mean(rnd.choices(xs, k=len(xs))) for _ in range(b)]
    return {"mean": m, "lo": _pct(ms, 0.025), "hi": _pct(ms, 0.975), "n": len(xs)}


def boot_joint(table: dict, b: int = B, seed: int = RNG_SEED) -> dict:
    """table {opponent: {seed: value}}: the mean over opponents of each opponent's mean, its interval with the seeds
    resampled jointly (one draw of seeds for all opponents; an opponent without a drawn seed is skipped in that
    draw). n = the distinct seeds."""
    seeds = sorted({s for v in table.values() for s in v}, key=str)
    opp = [o for o in table if table[o]]
    if not opp:
        return {"mean": None, "lo": None, "hi": None, "n": 0}

    def stat(draw):
        ms = []
        for o in opp:
            xs = [table[o][s] for s in draw if s in table[o]]
            if xs:
                ms.append(mean(xs))
        return mean(ms) if ms else None
    m = stat(seeds)
    if len(seeds) < 2:
        return {"mean": m, "lo": None, "hi": None, "n": len(seeds)}
    rnd = random.Random(seed)
    ms = [x for x in (stat(rnd.choices(seeds, k=len(seeds))) for _ in range(b)) if x is not None]
    return {"mean": m, "lo": _pct(ms, 0.025), "hi": _pct(ms, 0.975), "n": len(seeds)}


def paired(a: dict, b: dict, nboot: int = B, seed: int = RNG_SEED) -> dict:
    """{unit: value} of checkpoint a and of checkpoint b: the mean of b - a over the units both have, its interval,
    n and `sig` (the interval excludes 0)."""
    common = [k for k in a if k in b]
    d = {k: float(b[k]) - float(a[k]) for k in common}
    r = boot(d, nboot, seed)
    r["sig"] = r["lo"] is not None and (r["lo"] > 0 or r["hi"] < 0)
    return r
