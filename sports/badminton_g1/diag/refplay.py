"""The reference (camera) player in process against a level (core.local.play: rendering, the act lead, the opponent's
platform commands waited for): python diag/refplay.py LEVEL SEED MAX_STEPS OUT_DIR"""
import json, os, sys, time
sys.path.insert(0, "/repo")
from core import local
from core.episode import load_plugin
from core.sport import MatchConfig
PLUGIN = "/repo/sports/badminton_g1/plugin.py"
sport = load_plugin(PLUGIN)
lv, seed, max_steps, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
cfg = MatchConfig(sport="badminton_g1", format=f"match-l{lv}", seats=("A",), seed=seed, level=lv, action_level="high",
                  slowdown=20.0)
players = local.make_players(sport, cfg, {"A": "reference"}, plugin=PLUGIN)
t0 = time.time()
r = local.play(sport, cfg, players, data=out, plugin=PLUGIN, max_steps=max_steps, every=4)
print(json.dumps({k: r.get(k) for k in ("winner", "scores", "steps")}, default=str), "wall", round(time.time() - t0, 1))
