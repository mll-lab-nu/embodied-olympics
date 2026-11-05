"""The official opponent fielding a ground ball (format single, your batter idle at the plate): at its first pitch the
rules engine is told a fair ball in play (as tests/test_baseball.py in_play does) and the ball is put rolling from
the plate into the infield at a random speed and direction; the level's team fields it (its sight, chase, scoop) and
throws to first (its throw: level 1 the table throw, 2-4 the quick throw) or runs it there; your batter-runner walks
to first on FALCON (0.8 m/s).

    python3 sports/baseball/screen/groundball.py LEVEL SEED0 SEED1 OUT.json

OUT.json: per trial the ball's speed and direction, whether a fielder held it and when, the throws made (quick, why
not), the out at first and when, the opponent's falls.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "framework")]
from core.episode import load_plugin  # noqa: E402

SP = load_plugin(str(SPORT / "plugin.py"))
import numpy as np  # noqa: E402

import ball as BL  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from world import DT  # noqa: E402


def trial(level: int, seed: int) -> dict:
    g = np.random.default_rng([seed, 7])
    m = SP.build(MatchConfig(sport="baseball", format="single", seats=("A",), seed=seed, level=level,
                             action_level="low"))
    for _ in range(20):
        m.step()
    t = lambda: round(m.k * DT, 3)                       # noqa: E731
    u = m.ump
    b = m.entity_of(m.batter_slot())                    # your batter: after the contact the batter-runner
    m.report(t(), "pitch_released")
    u.released = u.crossed = m.k
    u.reached = u.judged = True
    m.report(t(), "pitch_result", "in_play")
    u.batted, m.stage = True, "play"
    m.report(t(), "fair")
    import field as F                                   # your batter-runner walks to first
    for c in ({"type": "walk_plan", "entity": b, "goal": [*F.base_xy(1), 0.8]},):   # (the bat: dropped by the platform)
        info = m.apply("A", c)
        assert "rejected" not in info, info
    speed, ang = float(g.uniform(5.0, 9.0)), float(g.uniform(-0.6, 0.6))
    m.W.put_ball((1.2, 0.0, BL.RADIUS + 0.002), (speed * math.cos(ang), speed * math.sin(ang), 0.0))
    out = {"level": level, "seed": seed, "speed": round(speed, 2), "dir_deg": round(math.degrees(ang), 1),
           "held": None, "out_first": None, "falls": 0}
    k0, fell = m.k, set()
    opp = set(m.on_field(m.scripted.side).values())
    for _ in range(4000):
        m.step()
        h = m.W.hands.holder
        if out["held"] is None and h is not None and h[0] in opp:
            out["held"] = round((m.k - k0) * DT, 2)
        for i in set(m.W.fell) - fell:
            if i in opp:
                out["falls"] += 1
        fell = set(m.W.fell)
        if any(d["kind"] == "out" for d in m.game.log):
            d = next(d for d in m.game.log if d["kind"] == "out")
            out["out_first"], out["how"] = round((m.k - k0) * DT, 2), d["text"][:60]
            break
        if m.stage != "play":
            break
    out["throws"] = m.scripted.record().get("throws")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    rows = [trial(int(a[0]), s) for s in range(int(a[1]), int(a[2]) + 1)]
    Path(a[3]).write_text(json.dumps(rows))
    print(f"L{a[0]}: held {sum(r['held'] is not None for r in rows)}/{len(rows)}, out at first "
          f"{sum(r['out_first'] is not None for r in rows)}, quick throws {sum(r['throws']['quick'] for r in rows)}, "
          f"falls {sum(r['falls'] for r in rows)}")
