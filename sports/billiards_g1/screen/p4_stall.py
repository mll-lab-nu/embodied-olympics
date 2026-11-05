"""P4 probe for D22 (stalling): the reference on the true positions (reference_truth) against the scripted opponent of
LEVEL, its chess clock run down by STALL seconds before each of its shots (clock_left_s, as core.turn passes it with a
shot). tools/screen/play.py passes no clocks, so this is its own loop (refcheck.reference_match's truth loop with the
clock). Runs in the sport's image with the simulator at /srv, like play.py:

    python3 /code/p4_stall.py --level L --seed S --stall T --out /out/result.json

result.json: won, the clock left, our shots, our fouls by reason (the text before the first ":"), the late shots
(D22), the ball share; "forfeit" when the clock ran out (core.turn's chess clock: the match lost on time)."""
import argparse
import json
import sys
import time

sys.path[:0] = ["/srv", "/srv/sport"]

from core import local  # noqa: E402
from core import spec as spec_mod  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import FINISHED, MatchConfig, Refused, parse_action  # noqa: E402

import builtin_players as bp  # noqa: E402

PLUGIN = "/srv/sport/plugin.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--stall", type=float, required=True, help="seconds of the shooter's clock before each shot")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    sport = load_plugin(PLUGIN)
    cfg = MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=a.seed, first="A",
                      action_level="low", level=a.level)
    m = sport.build(cfg)
    layer = sport.action_layer("low")
    views = local.Views(sport, cfg, m, spec_mod.load(PLUGIN), False, PLUGIN)
    player = bp.TRUTH_PLAYERS["reference_truth"](local.seat_spec(sport, cfg, "A", plugin=PLUGIN), "A", a.seed)
    clock, last, refused, forfeit = 3600.0, None, 0, False
    while m.phase().state != FINISHED:
        v = views.view("A", {"phase": "play", "turn": "you", "your_turn": True, "done": False})
        v["truth"] = dict(m.g.pos)
        n = v["state"].get("shot_number")
        if n != last:                                  # a new shot of ours: the stall runs down our clock first
            clock -= a.stall
            last = n
        if clock <= 0.0:
            forfeit = True                             # core.turn: a clock at 0 loses the match
            break
        try:
            cmd = parse_action(layer, "A", player.act(v), m, {"clock_left_s": {"A": clock}})
        except Refused:
            refused += 1
            if refused > local.MAX_REFUSED:
                raise
            continue
        m.apply("A", layer.lower("A", cmd, None, m)[0])
    shots = m.g.shots
    ours = [s for s in shots if s["player"] == 0]
    fouls: dict = {}
    for s in ours:
        if s["foul"]:
            k = str(s["foul"]).split(":")[0]
            fouls[k] = fouls.get(k, 0) + 1
    late = sum(1 for d in m.g.decisions if d.get("late_s"))
    won = (not forfeit) and m.g.winner == 0
    ff = m.final_fields() if m.phase().state == FINISHED else {}
    out = {"level": a.level, "seed": a.seed, "stall_s": a.stall, "won": bool(won), "forfeit": forfeit,
           "clock_left_s": round(clock, 1), "our_shots": len(ours), "our_fouls": fouls, "late_shots": late,
           "opponent_shots": len(shots) - len(ours), "ball_share": ff.get("ball_share"), "result": ff.get("result"),
           "refused": refused, "wall_s": round(time.time() - t0, 1)}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
