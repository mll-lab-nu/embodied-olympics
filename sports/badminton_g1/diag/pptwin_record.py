"""G1PPTWIN (11-03), platform diagnostics: one recorded duel (core.local.play, episode.jsonl for the renderer) between
two practice-player classes, both reading the shuttle's true state (the practice params with a seat that is neither:
plugin.observe gives practice_truth to both, as PPREELS records practice player vs practice player). Each class is
called at its own rate (every_s; local.play calls every control step, a slower class acts on its own steps only).

    python3 diag/pptwin_record.py --seed 1 --a twinstroke:TwinStrokePartner --b truthpartner:TruthPartner --out DIR
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for p in (os.path.join(SPORT, "practice_player"), SPORT, ROOT, os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["RO_PP_TRUTH"] = "1"

from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--first", default="A")
ap.add_argument("--a", default="twinstroke:TwinStrokePartner")
ap.add_argument("--b", default="twinstroke:TwinStrokePartner")
ap.add_argument("--out", required=True)
a = ap.parse_args()

PLUGIN = os.path.join(SPORT, "plugin.py")
S = load_plugin(PLUGIN)
cfg = MatchConfig(sport="badminton_g1", format="duel", seats=("A", "B"), seed=a.seed, first=a.first, slowdown=None,
                  action_level="low", params={"practice": {"opponent": "practice_player", "seat": "Z"}})


class Every:
    """A practice player called at its own rate (every_s), as the practice world calls it."""

    def __init__(self, p):
        self.p = p
        self.n = max(1, int(round(getattr(p, "every_s", 0.02) / 0.01)))

    def act(self, view):
        k = int(((view.get("state") or {}).get("step")) or 0)
        if k % self.n:
            return None
        return self.p.act(view)


players = {}
for seat, ref in (("A", a.a), ("B", a.b)):
    mod, _, cls = ref.partition(":")
    players[seat] = Every(getattr(importlib.import_module(mod), cls)(local.seat_spec(S, cfg, seat, plugin=PLUGIN), seat,
                                                                     a.seed))
if a.out.endswith(".json"):                     # (a runner that appends --out NAME.json: the directory NAME)
    a.out = a.out[:-5]
os.makedirs(a.out, exist_ok=True)
t0 = time.time()
r = local.play(S, cfg, players, data=a.out, plugin=PLUGIN, render=False, every=1)
f = r.get("final_fields") or {}
out = {**{k: r.get(k) for k in ("scores", "winner", "k", "digest", "decided_by")}, "a": a.a, "b": a.b, "seed": a.seed,
       "policy": os.environ.get("TWINSTROKE_POLICY"), "wall_s": round(time.time() - t0, 1),
       "points": [{"winner": p.get("winner"), "how": p.get("how")} for p in (f.get("points") or [])],
       "hits": f.get("hits")}
json.dump(out, open(os.path.join(a.out, "record.json"), "w"), default=str)
print(json.dumps({k: out[k] for k in ("scores", "winner", "k", "wall_s")}, default=str), flush=True)
