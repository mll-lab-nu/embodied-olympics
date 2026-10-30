"""The practice player (practice_player/partner.py) in process (core.local.play, rendering): format duel, seat A = PLAYER_A
("partner", "reference" or "idle"), seat B = the partner. Its strength and whether it keeps a rally going.

    python diag/practice_player_play.py PLAYER_A SEED MAX_STEPS OUT_DIR
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [REPO, os.path.join(HERE, "practice_player")]
from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = os.path.join(HERE, "plugin.py")
sport = load_plugin(PLUGIN)
import partner  # noqa: E402

who, seed, max_steps, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
cfg = MatchConfig(sport="badminton_g1", format="duel", seats=("A", "B"), seed=seed, first="B", action_level="high",
                  slowdown=20.0)
spec = {s: local.seat_spec(sport, cfg, s, plugin=PLUGIN) for s in ("A", "B")}
table = dict(sport.players(), partner=partner.Partner)
players = {"A": table[who](spec["A"], "A", seed), "B": partner.Partner(spec["B"], "B", seed)}
t0 = time.time()
r = local.play(sport, cfg, players, data=out, plugin=PLUGIN, max_steps=max_steps, every=4)
f = r["final_fields"]
print(json.dumps({"scores": r.get("scores"), "hits": f["hits"], "points": [p["how"][:60] for p in f["points"]]}),
      "wall", round(time.time() - t0, 1))
