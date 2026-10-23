"""Where a pitch's time goes (the coordinator's pace question of 2026-10-23): the truth reference (seat A, the high level)
against the official opponent at LEVEL, every pitch split into: placed -> released (the pitcher's wait and its
delivery), released -> judged (the flight to the plate's plane), judged -> dead (the play, or waiting for time), dead
-> the next placing (the result shown, DEAD_S); by the pitching side and whether the bases were empty and the ball was
put in play.

    python3 sports/baseball/screen/pace.py LEVEL SEED STEPS OUT.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "framework")]
from core.episode import load_plugin  # noqa: E402

load_plugin(str(SPORT / "plugin.py"))
import numpy as np  # noqa: E402

import builtin_players as BP  # noqa: E402
import plugin as P  # noqa: E402
import reference_check as RC  # noqa: E402
from core import local  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from world import DT  # noqa: E402


def run(level: int, seed: int, steps: int) -> list:
    rows, cur = [], {}
    rec = RC._Recorded(P.SPORT)

    class Probe:
        def __getattr__(self, name):
            return getattr(rec, name)

        def build(self, cfg):
            m = rec.build(cfg)
            step = m.step

            def probed():
                unit = m.n_unit
                ev = step()
                if m.n_unit != unit or not cur:              # a new pitch placed
                    if cur.get("place") is not None:
                        cur["next"] = m.k
                        rows.append(dict(cur))
                    cur.clear()
                    cur.update(place=m.k, pitching=m.fielding(), empty=not any(m.game.bases()), release=None,
                               judged=None, dead=None, result=None)
                u = m.ump
                if cur.get("release") is None and u is not None and u.released is not None:
                    cur["release"] = u.released
                if cur.get("judged") is None and m.stage == "play":
                    cur["judged"] = m.k
                if cur.get("dead") is None and m.stage == "dead":
                    cur["dead"] = m.k
                if u is not None and u.info.get("result"):
                    cur["result"] = u.info["result"]
                return ev
            m.step = probed
            return m

    cfg = MatchConfig(sport="baseball", format="single", seats=("A",), seed=seed, action_level="high", level=level)
    plugin = P.HERE + "/plugin.py"
    spec = local.seat_spec(P.SPORT, cfg, "A", plugin=plugin)
    ref = BP.Reference(spec, "A", seed, eye=RC.TruthEye(lambda: rec.match.W.ball_pos()))
    local.play(Probe(), cfg, {"A": ref}, render=False, plugin=plugin, max_steps=steps)
    return rows


def summary(rows) -> dict:
    out = {}
    for r in rows:
        if r["release"] is None:
            continue
        key = f"{'opponent' if r['pitching'] == 'opponent' else 'reference'} pitching, " \
              f"{'bases empty' if r['empty'] else 'runners on'}, {'in play' if r['result'] == 'in_play' else 'not in play'}"
        j = r["judged"] or r["release"]
        d = r["dead"] or r["next"]
        seg = [(r["release"] - r["place"]) * DT, (j - r["release"]) * DT, (d - j) * DT, (r["next"] - d) * DT]
        out.setdefault(key, []).append(seg)
    return {k: {"n": len(v), "placed->released": round(float(np.median([s[0] for s in v])), 2),
                "flight": round(float(np.median([s[1] for s in v])), 2),
                "judged->dead": round(float(np.median([s[2] for s in v])), 2),
                "dead->next": round(float(np.median([s[3] for s in v])), 2),
                "total": round(float(np.median([sum(s) for s in v])), 2)} for k, v in sorted(out.items())}


if __name__ == "__main__":
    a = sys.argv[1:]
    rows = run(int(a[0]), int(a[1]), int(a[2]))
    Path(a[3]).write_text(json.dumps({"rows": rows, "summary": summary(rows)}))
    print(json.dumps(summary(rows), indent=1))
