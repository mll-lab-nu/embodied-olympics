"""One screening match of billiards_g1 (eightball against the scripted opponent) with a hooks.py variant, for the
turn protocol: tools/screen/play.py drives the realtime loop (m.step() every step), which a turn sport does not have
(its matches fail at once: 'BilliardsMatch' object has no attribute 'step'). This is the stage-5 reference check's
loop (refcheck.reference_match, truth branch) with any variant of hooks.py: its view (images when hooks.wants_images,
the true positions by hooks.augment_view), its act, the action layer, the shot applied; the opponent plays inside the
match. result.json as play.py writes it (variant, level, seed, scores, winner, final_fields and hooks.summary), so
tools/screen/gates.py reads it. Runs in the sport's image with the simulator at /srv and this folder at /code:

    python3 /code/turn_play.py --variant V --level L --seed S --out /out/result.json [--max-acts N]

--max-acts N: stop after N accepted shots (a smoke; the result says unfinished)."""
import argparse
import json
import sys
import time

sys.path[:0] = ["/srv", "/srv/sport", "/code"]

import hooks as H  # noqa: E402
from core import local  # noqa: E402
from core import spec as spec_mod  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import FINISHED, MatchConfig, Refused, parse_action  # noqa: E402

PLUGIN = "/srv/sport/plugin.py"


def plain(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-acts", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    sport = load_plugin(PLUGIN)
    cfg = MatchConfig(sport="billiards_g1", format=H.FORMAT, seats=("A",), seed=a.seed, first="A",
                      action_level=H.ACTION_LEVEL, level=a.level)
    m = sport.build(cfg)
    layer = sport.action_layer(H.ACTION_LEVEL)
    seat = "A"                       # `views` and `seat` by these names: builtin_players.observer() finds them
    player = H.make_player(a.variant, local.seat_spec(sport, cfg, seat, plugin=PLUGIN), seat, a.seed, 0, {})
    views = local.Views(sport, cfg, m, spec_mod.load(PLUGIN), bool(H.wants_images(player, m, seat)), PLUGIN)
    refused = acts = 0
    while m.phase().state != FINISHED and not (a.max_acts and acts >= a.max_acts):
        v = views.view(seat, {"phase": "play", "turn": "you", "your_turn": True, "done": False})
        H.augment_view(v, m, seat, player)
        try:
            cmd = parse_action(layer, seat, player.act(v), m, {"clock_left_s": {seat: 3600.0}})
        except Refused:
            refused += 1
            if refused > local.MAX_REFUSED:
                raise
            continue
        m.apply(seat, layer.lower(seat, cmd, None, m)[0])
        acts += 1
    finished = m.phase().state == FINISHED
    res = {"sport": "billiards_g1", "variant": a.variant, "format": H.FORMAT, "level": a.level, "seed": a.seed,
           "finished": finished, "wall_s": round(time.time() - t0, 1), "scores": m.scores(),
           "winner": ("A" if m.g.winner == 0 else "OPPONENT") if finished else None, "refused": {seat: refused},
           "acts": {seat: acts}, "final_fields": m.final_fields(), "loop": "turn_play.py (refcheck's truth loop)"}
    res["summary"] = H.summary(res, {seat: player})
    with open(a.out, "w") as f:
        json.dump(res, f, default=plain)
    print(json.dumps({k: res[k] for k in ("variant", "level", "seed", "finished", "winner", "wall_s")}),
          json.dumps(res["summary"], default=plain))


if __name__ == "__main__":
    main()
