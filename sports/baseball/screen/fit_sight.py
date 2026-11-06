"""The peer levels' sight (scripted.Sight) fitted to the camera reference's looks (sport.toml D13).

    python3 sports/baseball/screen/fit_sight.py measure SEED STEPS OUT.json   # one camera reference match's looks
    python3 sports/baseball/screen/fit_sight.py fit DIR [SIGMA_PX,...] [MISS,...]   # the model against them

measure: the camera reference (builtin_players.Reference, the high level, only its two fixed cameras drawn) against
level 1 for STEPS control steps; every look of its eye (Eye.see) logged with the ball's true position (k, stage,
batted, the chosen point, its candidates, truth, velocity, holder). fit: per phase (a pitch's flight from 0.25 m to
6.2 m in front of the plate; the ball in play, free, in the air or on the ground) the share of looks with a point and
its error against the truth (median, p90 per axis, the share off by more than 0.5 m), the reference's and the model's
(scripted.Sight at level 3 on the same true positions) for each SIGMA_PX and MISS given. 2026-10-23: 6 matches x 20 000
steps (15 594 looks): pitch seen 77 %, median 1.0 / 0.3 / 1.5 cm (x, y, z; z biased +1.3 cm: the spot is the ball's
lit top); the model at 0.6 px, 12 %: seen 78 %, 1.1 / 0.5 / 1.3 cm. After the contact the reference saw the ball in
47 % (in the air) and 3 % (on the ground) of its looks (its eye looks for new white spots): the model keeps the
cameras' geometry there (64 %, 59 %).
"""
import glob
import json
import os
import sys
import time

SPORT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(SPORT))
sys.path[:0] = [REPO, os.path.join(REPO, "framework")]
from core.episode import load_plugin  # noqa: E402

load_plugin(os.path.join(SPORT, "plugin.py"))
import numpy as np  # noqa: E402

import ball as BL  # noqa: E402
import builtin_players as BP  # noqa: E402
import match as M  # noqa: E402
import scripted  # noqa: E402
import plugin as P  # noqa: E402
from core import local  # noqa: E402
from core.sport import MatchConfig  # noqa: E402


def measure(seed: int, steps: int, out: str):
    rows = []

    class Rec:
        def __init__(self, sport):
            self.sport, self.match = sport, None

        def __getattr__(self, n):
            return getattr(self.sport, n)

        def build(self, cfg):
            m = self.sport.build(cfg)
            m.cameras = lambda seat, query=None: [M.BROADCAST, M.CENTREFIELD]     # the reference's two
            self.match = m
            return m

    sport = Rec(P.SPORT)

    class LogEye(BP.Eye):
        def see(self, view, guess=None, ok=None, gate=BP.GATE, ground=True, pair=BP.PAIR_M):
            m = sport.match
            pts = self.points(view, ground, pair)
            if guess is not None:
                cand = [p for p in pts if np.linalg.norm(p - guess) < gate]
                best = min(cand, key=lambda p: np.linalg.norm(p - guess), default=None)
            else:
                best = next((p for p in pts if ok is None or ok(p)), None)
            if best is not None:
                self.last = best
            h = m.W.hands.holder
            r4 = lambda v: [round(float(x), 4) for x in v]                    # noqa: E731
            rows.append({"k": m.k, "stage": m.stage, "batted": m.game.play.get("batted"), "ground": ground,
                         "best": None if best is None else r4(best), "pts": [r4(p) for p in pts[:6]],
                         "truth": r4(m.W.ball_pos()), "vel": r4(m.W.ball_vel()), "held": None if h is None else list(h)})
            return best

    cfg = MatchConfig(sport="baseball", format="match", seats=("A",), seed=seed, action_level="high", level=1)
    plugin = P.HERE + "/plugin.py"
    spec = local.seat_spec(P.SPORT, cfg, "A", plugin=plugin)
    t0 = time.time()
    r = local.play(sport, cfg, {"A": BP.Reference(spec, "A", seed, eye=LogEye(spec))}, render=True, plugin=plugin,
                   max_steps=steps)
    with open(out, "w") as f:
        json.dump({"rows": rows, "k": r["k"], "wall_s": time.time() - t0, "scores": r["scores"]}, f)


def phase(r):
    t = np.array(r["truth"])
    if r["stage"] == "pitch":
        return "pitch" if 0.25 < t[0] < 6.2 and r["held"] is None else None
    if r["stage"] != "play" or r["held"] is not None:
        return None
    return "air" if t[2] > BL.RADIUS + 0.05 else "ground"


def summary(items) -> dict:
    out = {}
    for ph in ("pitch", "air", "ground"):
        xs = [(t, b) for p, t, b in items if p == ph]
        if not xs:
            continue
        got = np.array([np.array(b) - np.array(t) for t, b in xs if b is not None]).reshape(-1, 3)
        e, n3 = np.abs(got), np.linalg.norm(got, axis=1)
        out[ph] = {"n": len(xs), "seen": round(len(got) / len(xs), 3),
                   "median_m": np.round(np.median(e, 0), 3).tolist() if len(e) else None,
                   "p90_m": np.round(np.percentile(e, 90, 0), 3).tolist() if len(e) else None,
                   "off_0.5m": round(float((n3 > 0.5).mean()), 3) if len(n3) else None}
    return out


def fit(d: str, sigmas=(scripted.SIGMA_PX,), misses=(scripted.MISS,)):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        with open(f) as fh:
            rows += json.load(fh)["rows"]
    items = [x for x in ((phase(r), r["truth"], r["best"]) for r in rows) if x[0]]
    print("reference", json.dumps(summary(items)))
    for sig in sigmas:
        for miss in misses:
            scripted.SIGMA_PX, scripted.MISS = sig, miss
            S = scripted.Sight("reference", np.random.default_rng(1))
            mod = []
            for ph, t, _ in items:
                S.ring = [np.array(t, float)]
                mod.append((ph, t, S.look(ph == "pitch")))
            print("model", sig, miss, json.dumps(summary(mod)))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "measure":
        measure(int(a[1]), int(a[2]), a[3])
    else:
        fit(a[1], *([float(x) for x in s.split(",")] for s in a[2:4]))
