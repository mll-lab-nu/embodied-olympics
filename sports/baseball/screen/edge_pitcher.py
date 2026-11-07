"""The edge pitcher: the truth reference (builtin_players.Reference, the ball's true position) on seat A that pitches
only where the official opponent's batters were found weakest (task 40's practice player against g1-14's L4, now L3, 2026-11-02:
the zone's high outside corner taken for called strikes, its outside edge and its bottom swung at and missed), against
the official opponent at LEVEL, format match (you bat first), played as tools/check stage 5 plays the truth
reference. A test of the opponent's batting, not an opponent.

    python3 sports/baseball/screen/edge_pitcher.py match MODE LEVEL SEED OUT.json   # MODE: edges | normal
    python3 sports/baseball/screen/edge_pitcher.py table DIR [DIR ...]

edges: each pitch aimed at one of SPOTS (drawn per pitch from the seat's own stream: a region, then a point in it
uniformly) at the reference's speed, its aim corrected as the reference corrects it (learn, against the target);
normal: the truth reference as it is (stage 5's). OUT.json: the opponent's plate appearances and strikeouts, every
pitch the opponent batted against (match.pitches: result, swung, cross, contact; edges: its target) and the score.
"""
import glob
import json
import os
import sys
import time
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

PLUGIN = str(SPORT / "plugin.py")

SPOTS = {   # region -> ((y lo, y hi), (z lo, z hi)) where a pitch crosses the zone's plane (x = 0.2155 m)
    "high_out": ((-0.20, -0.12), (0.64, 0.74)),     # 30/30 taken by the top level, called strikes
    "out_edge": ((-0.26, -0.22), (0.40, 0.62)),     # 16/16 swung at and missed
    "low": ((-0.12, 0.06), (0.31, 0.35)),           # swung at and missed
}


class EdgePitcher(BP.Reference):
    """The truth reference pitching at SPOTS (the reference's aim is its module's PITCH_AIM: set per pitch)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.spots = np.random.default_rng(int(kw.get("seed", a[2] if len(a) > 2 else 0)) * 31 + 17)
        self.target, self.targets = None, []

    def pitch(self, me, g):
        if self.target is None:
            name = list(SPOTS)[int(self.spots.integers(len(SPOTS)))]
            (y0, y1), (z0, z1) = SPOTS[name]
            self.target = (name, float(self.spots.uniform(y0, y1)), float(self.spots.uniform(z0, z1)))
        BP.PITCH_AIM = self.target[1:]
        out = super().pitch(me, g)
        if out is not None:
            self.targets.append(list(self.target))
        return out

    def learn(self):
        if self.target is not None and self.pitched is not None:
            BP.PITCH_AIM = self.target[1:]      # its correction against the pitch's own target
        super().learn()
        if self.pitched is not None:
            self.target = None


def play(mode: str, level: int, seed: int) -> dict:
    """One match as tools/check stage 5 plays the truth reference (reference_check.reference_match; the official
    opponent a platform seat), seat A the EdgePitcher (edges) or the reference itself (normal)."""
    cfg = MatchConfig(sport="baseball", format="match", seats=("A",), seed=seed, action_level="high", level=level)
    sport = RC._Recorded(P.SPORT)
    spec = local.seat_spec(P.SPORT, cfg, "A", plugin=PLUGIN)
    eye = RC.TruthEye(lambda: sport.match.W.ball_pos())
    ref = (EdgePitcher if mode == "edges" else BP.Reference)(spec, "A", seed, eye=eye)
    t0 = time.time()
    r = local.play(sport, cfg, {"A": ref}, render=False, plugin=PLUGIN)
    m, ff = sport.match, r["final_fields"]
    opp = ff["stats"]["opponent"]
    pitches = [p for p in m.pitches if p.get("batting") != "A"]
    if mode == "edges":                          # the targets in pitch order (one per pitch the reference threw)
        for p, tg in zip(pitches, ref.targets):
            p["target"] = tg
    return {"mode": mode, "level": level, "seed": seed, "won": r["winner"] == "A", "finished": r["finished"],
            "scores": [r["scores"]["A"], r["scores"]["opponent"]], "k": r["k"],
            "pa": opp.get("plate_appearances"), "strikeouts": opp["outs"].get("strikeout", 0), "stats": ff["stats"],
            "pitches": pitches, "wall_s": round(time.time() - t0, 1)}


def table(dirs) -> str:
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            try:
                rows.append(json.load(open(f)))
            except (OSError, ValueError):
                pass
    out = ["| mode | level | matches | PA | K | K/PA | called strikes | swinging strikes | in play | won |",
           "|" + "---|" * 10]
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["mode"], r["level"]), []).append(r)
    for (mode, lv), rs in sorted(groups.items()):
        pa, k = sum(r["pa"] or 0 for r in rs), sum(r["strikeouts"] for r in rs)
        res = [p.get("result") for r in rs for p in r["pitches"]]
        out.append(f"| {mode} | L{lv} | {len(rs)} | {pa} | {k} | {k / max(pa, 1):.2f} | {res.count('called_strike')} | "
                   f"{res.count('swinging_strike')} | {res.count('in_play')} | {sum(r['won'] for r in rs)} |")
    return "\n".join(out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "match":
        Path(a[4]).parent.mkdir(parents=True, exist_ok=True)
        res = play(a[1], int(a[2]), int(a[3]))
        Path(a[4]).write_text(json.dumps(res, default=float))
        print(json.dumps({k: res[k] for k in ("mode", "level", "seed", "won", "scores", "pa", "strikeouts", "wall_s")}))
    elif a[0] == "table":
        print(table(a[1:]))
