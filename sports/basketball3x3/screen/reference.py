"""tools/check stage 5's [reference] match hook (sport.toml [reference] match = "screen.reference:match"; the
reference check, tools/check.py stage_reference): one coach match of the reference against the scripted level in
process, by core/local.py, as the goldens and the screening play.

low-15: the reference walks on its own walker, so its coach seat sends one batch of its three robots' commands every
world step (core 0.5.22: local.receive, the player's local_every_s); tools/screen/play.py takes one act a seat every
`every` steps, so this hook plays through core/local.py instead of the shared hook (tools/screen/reference_hook.py).

  perception "truth"   the reference with the ball's true position (screen/hooks.py CoachTruth: the calibration)
             "camera"  the reference unchanged (builtin_players.CoachReference: its head cameras, images rendered)
The first check ball alternates with the seed (odd: the reference's team, A; even: the scripted team), so a seed set
plays both first possessions. `won` follows the sport's rule for a level score (plugin.level_end, screen/hooks.py
summary): a game the coin toss decided (or a draw) is no win."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)


def match(format="match", level=None, seed=1, perception="truth", first=None):
    if SPORT not in sys.path:
        sys.path.insert(0, SPORT)
    from core import local
    from core.episode import load_plugin
    from core.sport import MatchConfig

    import builtin_players as BP
    from screen import hooks as H

    plugin = os.path.join(SPORT, "plugin.py")
    S = load_plugin(plugin)
    tap = {}

    class Tap:  # the sport, with the match it builds kept (the truth's source)
        def __getattr__(self, name):
            return getattr(S, name)

        def build(self, cfg):
            tap["m"] = S.build(cfg)
            return tap["m"]

    seats = ("A",) if format == "match" else ("A", "B")
    first = first or ("A" if int(seed) % 2 else "B")
    cfg = MatchConfig(sport="basketball3x3", format=format, seats=seats, seed=int(seed), first=first,
                      level=None if level is None else int(level), action_level="low")
    spec = local.seat_spec(S, cfg, "A", plugin=plugin)
    if perception == "camera":
        ref = BP.Reference(spec, "A", int(seed))
    else:
        coach = H.CoachTruth(spec, "A", int(seed))

        class Truth:  # the true ball in each view (screen/hooks.py augment_view's, without its match list)
            def __getattr__(self, name):
                return getattr(coach, name)

            def act(self, view):
                view = dict(view, truth_ball=[float(x) for x in tap["m"].w.ball_pos()])
                return coach.act(view)

        ref = Truth()
    players = {"A": ref}
    if format != "match":
        players["B"] = BP.Reference(local.seat_spec(S, cfg, "B", plugin=plugin), "B", int(seed))
    r = local.play(Tap(), cfg, players, plugin=plugin, render=perception == "camera")
    sc = r["scores"]
    ours = float(sc.get("A", 0))
    theirs = float(sum(v for k, v in sc.items() if k != "A"))
    level_score = r.get("decided_by") in ("coin_toss", "draw")
    ff = r.get("final_fields") or {}
    gu = ff.get("getting_up") or {}
    return {"won": r.get("winner") == "A" and not level_score, "scores": [ours, theirs],
            "report": {"level_score": [int(level_score), 1],
                       "own_falls": [sum(1 for k, v in gu.items() if k.startswith("A") and v.get("down_s", 0) > 0), 3]},
            "perception": perception, "first": first, "decided_by": r.get("decided_by"), "k": r.get("k")}
