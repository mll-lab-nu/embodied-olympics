"""Does the pitcher stay up after b9's pitches (b9.pitch_share's: the zone's 9 points at every speed of b9.SPEEDS)?
Each pitch thrown as a match throws it (throwing.plan: the ball let go, the held legs back LEGS_BACK after), then
standing to calibrate.THROW_POST control steps after the rows; per world (b9.setup's sense) the pitches that fell and
the largest turn of the body (deg).

    python3 screen/pitch_stand.py [platform|exact|SEED ...]      (default: b9.SENSES)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import b9                       # noqa: E402
import calibrate as C           # noqa: E402
import field as F               # noqa: E402
import robots as R              # noqa: E402
import throwing                 # noqa: E402


def stand(sense) -> dict:
    base, i = b9.setup(sense=sense), R.PITCHER
    mid = 0.5 * (F.ZONE_LO + F.ZONE_HI)
    fell, turns = [], []
    for speed in b9.SPEEDS:
        for spot in [(y, z) for z in (F.ZONE_LO, mid, F.ZONE_HI) for y in (-F.ZONE_HALF, 0.0, F.ZONE_HALF)]:
            w = base.copy()
            team, arb = w.team, w.team.arbs[i]
            T = throwing.hand(arb.sense is not None)
            el, az, c, _ = throwing.aim_pitch(speed, spot, team.pos(i), team.heading(i), T=T)
            got, why = throwing.plan(c["speed"], el, math.degrees(az), team.heading(i), team.k, arb,
                                     arb.target()[12:29], T)
            if why:
                fell.append([speed, spot, why])
                continue
            plan, n, cell = got
            for cmd in throwing.commands(team, i, plan):
                team.command(i, cmd)
            w.release_after(i, n, plan["k0"], 0.0)
            h0, hs, down = team.heading(i), [], False
            for _ in range(throwing.STILL + len(plan["rows"]) + C.THROW_POST):
                down |= any(e["ev"] == "fall" and e.get("robot") == i for e in w.step())
                hs.append(team.heading(i))
            turns.append(float(np.abs(np.degrees(np.unwrap(np.r_[h0, hs]) - h0)).max()))
            if down:
                fell.append([speed, spot, [cell["scale"], cell["tilt"], cell["yaw"]]])
    return {"pitches": len(turns), "fell": fell, "turn deg (p50, p90, max)": np.percentile(turns, [50, 90, 100])
            .round(0).tolist()}


if __name__ == "__main__":
    for a in sys.argv[1:] or [str(s) for s in b9.SENSES]:
        print(a, json.dumps(stand(None if a == "platform" else a if a == "exact" else int(a))), flush=True)
