"""tools/check stage 5's reference check (docs/screening/README.md "Reference check", sport.toml [reference]): one
match of the built-in reference (builtin_players.Reference) on every seat, against the scripted team at `level` in
format single. perception "camera": the player unchanged (the fixed cameras' images); "truth": the same player with
its eye replaced by the ball's true position (screening only, no images drawn)."""
from __future__ import annotations

import numpy as np

import builtin_players as BP
import plugin as P
from core import local
from core.sport import MatchConfig


class TruthEye(BP.Eye):
    """The reference's eye with the ball's true position as its only point (the same gates and guesses)."""
    EXACT, FIRST_X = True, 4.8

    def __init__(self, ball):
        super().__init__({})
        self.ball = ball

    def points(self, view, ground: bool = True, pair: float = BP.PAIR_M) -> list:
        return [np.asarray(self.ball(), float)]


class _Recorded:
    """The sport, with the match it builds kept (the truth eye reads its ball)."""

    def __init__(self, sport):
        self.sport, self.match = sport, None

    def __getattr__(self, name):
        return getattr(self.sport, name)

    def build(self, cfg):
        self.match = self.sport.build(cfg)
        return self.match


def _counts(pitches: list, seat: str) -> dict:
    """Playability: the seat's pitches not called a ball (strikes, fouls, balls in play), its pitches seen put in
    play (match.Baseball.pitches)."""
    pitched = [e for e in pitches if e["batting"] != seat]
    batted = [e for e in pitches if e["batting"] == seat]
    return {"pitches not called a ball": [sum(e.get("result") not in ("ball", "hbp") for e in pitched), len(pitched)],
            "pitches put in play": [sum(e.get("result") == "in_play" for e in batted), len(batted)]}


def reference_match(format: str, level, seed: int, perception: str) -> dict:
    seats = ("A",) if format == "single" else ("A", "B")
    kw = {"level": level} if level is not None else {}
    if format != "single":                                  # a duel: both orders (single: you bat first, the format's)
        kw["first"] = seats[seed % 2]
    cfg = MatchConfig(sport=P.SPORT.name, format=format, seats=seats, seed=seed, action_level="high", **kw)
    sport = _Recorded(P.SPORT)
    truth = perception == "truth"
    plugin = P.HERE + "/plugin.py"
    players = {s: BP.Reference(local.seat_spec(P.SPORT, cfg, s, plugin=plugin), s, seed,
                               eye=TruthEye(lambda: sport.match.W.ball_pos()) if truth else None) for s in seats}
    r = local.play(sport, cfg, players, render=not truth, plugin=plugin)
    if not r["finished"]:
        raise RuntimeError(f"the match did not finish: {r}")
    sc = r["scores"]
    them = sc["opponent"] if format == "single" else sc["B"]
    return {"won": r["winner"] == "A", "scores": [sc["A"], them], "report": _counts(sport.match.pitches, "A")}
