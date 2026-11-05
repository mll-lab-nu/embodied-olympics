"""The official opponent's base running by level (its batter-runner's start and its time to first base, through the
gated hand-off to the runner: g1team.Players.legs_to_walker): a format single match where the opponent bats first;
at its first pitch the rules engine is told a fair ball in play (as tests/test_baseball.py in_play does), so its
batter becomes the batter-runner in its batting stance (the legs held), and the team's own base running (Team.run)
takes it to first base.

    python3 sports/baseball/screen/baserun.py LEVEL SEED0 SEED1 OUT.json

OUT.json: per trial the seconds from the fair call to the legs on the walker, to 0.5 m from the box and to first base
(the rules' base_touched), the hand-off's wait (steps), a fall.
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
from core.sport import MatchConfig  # noqa: E402
from world import DT  # noqa: E402


def trial(level: int, seed: int) -> dict:
    m = SP.build(MatchConfig(sport="baseball", format="single", seats=("A",), seed=seed, level=level,
                             action_level="low", first="opponent"))
    for _ in range(20):
        m.step()
    assert m.batting() == "opponent"
    t = lambda: round(m.k * DT, 3)                       # noqa: E731
    u = m.ump
    m.report(t(), "pitch_released")
    u.released = u.crossed = m.k
    u.reached = u.judged = True
    m.report(t(), "pitch_result", "in_play")
    u.batted, m.stage = True, "play"
    m.report(t(), "fair")
    s = m.batter_slot() if m.batter_slot() is not None else next(iter(m.slots.values()))
    rid = next(r for r, x in m.slots.items() if x == s)
    T, k0, xy = m.W.team, m.k, m.W.team.pos(s)
    out = {"level": level, "seed": seed, "walk": None, "move": None, "first": None, "fall": False}
    n_log = len(T.handoff_log)
    for _ in range(3000):
        m.step()
        if out["walk"] is None and T.arbs[s].owner["legs"] == "walk":
            out["walk"] = round((m.k - k0) * DT, 2)
        if out["move"] is None and math.dist(T.pos(s), xy) > 0.5:
            out["move"] = round((m.k - k0) * DT, 2)
        r = next((r for r in m.game.runners() if r["rid"] == rid), None)
        if r is not None and r["base"] >= 1:
            out["first"] = round((m.k - k0) * DT, 2)
            break
        if s in m.W.fell:
            out["fall"] = True
        if r is None:
            break
    out["handoff_wait"] = [h[2] for h in T.handoff_log[n_log:] if h[0] == s]
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    rows = [trial(int(a[0]), s) for s in range(int(a[1]), int(a[2]) + 1)]
    Path(a[3]).write_text(json.dumps(rows))
    ok = sorted(r["first"] for r in rows if r["first"] is not None)
    print(f"L{a[0]}: {len(ok)}/{len(rows)} reached first, median {ok[len(ok) // 2] if ok else None} s; legs walking "
          f"median {sorted(r['walk'] for r in rows if r['walk'] is not None)[len(rows) // 2 - 1] if rows else None} s; "
          f"falls {sum(r['fall'] for r in rows)}")
