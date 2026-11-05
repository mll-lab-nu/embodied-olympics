"""The no-draw decision chain (docs/framework_zh.md §5): a forfeit (a core decision: review or clock time, abandonment,
or a side that never started, "no_show"; sides that retired before it rank last, the last to retire first), then the
sport's tiebreaks in order (rulebook result -> rulebook tiebreak -> capped extra play -> last resort; the last one must
decide). A match with more than two sides is decided by the sport's classification (Match.ranking, best first). A solo
match (single format without an opponent: tiebreaks() == []) has no winner; its result is the score against the
success line. A match that did not finish has no winner.

Draws (core 0.5.2): only where the Run's fixture allows them (eo-fixture/1 `draws`, e.g. a football round-robin
fixture) and the sport declares where a draw stands (sport.toml [tiebreaks] draw_after: the last tiebreak that still
applies, e.g. "goals"): then MatchConfig.draws holds that tiebreak's name, the world does not play the later ones (no
shoot-out) and a match still level after it ends as a draw: winner None, decided_by "draw", draw True. Every other
match is decided as before (a playoff or an open-board fixture of the same Task goes to the shoot-out)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .sport import FINISHED


@dataclass
class Outcome:
    winner: str | None
    decided_by: str
    scores: dict
    ranking: list = field(default_factory=list)
    solo: bool = False
    draw: bool = False                          # core 0.5.2: a level match where the fixture allows a draw


DRAW = "draw"                                   # Outcome.decided_by of a draw


class DrawError(ValueError):
    """The fixture allows a draw but the sport declares no draw point (sport.toml [tiebreaks] draw_after)."""


def tiebreak_order(decl: dict, fmt: str | None = None) -> list | None:
    """The tiebreak names of format `fmt` (core 0.5.27, a race format's freeze 11-04): sport.toml [formats.<fmt>]
    tiebreaks_order when the format declares its own (a format decided otherwise than the sport's others, e.g. a
    six-car race ranked by points among two-side formats), else the sport's one [tiebreaks] order (every sport that
    declares no per-format order: unchanged). None: no order declared."""
    f = ((decl.get("formats") or {}).get(fmt) or {}) if fmt else {}
    own = f.get("tiebreaks_order")
    if own is not None:
        return [str(x) for x in own]
    order = (decl.get("tiebreaks") or {}).get("order")
    return None if order is None else [str(x) for x in order]


def draw_point(decl: dict) -> str | None:
    """sport.toml [tiebreaks] draw_after: the last tiebreak that applies when the fixture allows a draw (None: the
    sport's matches are always decided)."""
    v = (decl.get("tiebreaks") or {}).get("draw_after")
    return str(v) if v else None


def with_draws(cfg, decl: dict, allowed: bool):
    """The match config with MatchConfig.draws set from the fixture's `draws` and the sport's draw point; a fixture
    that allows draws for a sport without one is refused (DrawError), never played as a decided match."""
    import dataclasses  # noqa: PLC0415
    if not allowed:
        return dataclasses.replace(cfg, draws=None) if getattr(cfg, "draws", None) else cfg
    point = draw_point(decl)
    if point is None:
        raise DrawError(f"the fixture allows a draw but sport {decl.get('sport', {}).get('name')!r} declares no draw "
                        "point (sport.toml [tiebreaks] draw_after): its matches are always decided")
    order = list((decl.get("tiebreaks") or {}).get("order") or [])
    if order and point not in order:
        raise DrawError(f"sport.toml [tiebreaks] draw_after = {point!r} is not in [tiebreaks] order {order}")
    return dataclasses.replace(cfg, draws=point)


def decide(match, forfeit_seat: str | None = None, why: str | None = None, sides=("A", "B"),
           side_of=lambda s: s, retired=(), draw_after: str | None = None) -> Outcome:
    """`draw_after` (core 0.5.2): MatchConfig.draws, the last tiebreak that applies when the fixture allows a draw;
    a two-side match still level after it is a draw. None: the last tiebreak must decide."""
    scores = match.scores()
    sides = list(sides)
    rules = match.tiebreaks()
    solo = len(sides) == 1 and not rules
    if forfeit_seat is not None:
        lost = side_of(forfeit_seat)
        others = [s for s in sides if s != lost and s not in retired]
        if len(others) == 1:
            return Outcome(others[0], f"forfeit:{why}", scores, others + [lost] + list(reversed(retired)))
        if not others and len(sides) == 1:       # a single player who forfeits loses (to the line or the opponent)
            return Outcome(None, f"forfeit:{why}", scores, [], solo)
    if match.phase().state != FINISHED:
        return Outcome(None, "unfinished", scores, [], solo)
    if solo:
        return Outcome(None, "score", scores, list(sides), True)
    if len(sides) > 2:
        ranking = list(match.ranking() or [])
        if sorted(ranking) != sorted(sides):
            raise RuntimeError("a match of more than two sides must rank every side (Match.ranking)")
        # core 0.4.0 (eo-seat/1 9.7): the sides that left are ranked after those still in play, in the sport's order
        # (a no-op for a sport that ranks its retired sides last already)
        ranking = [s for s in ranking if s not in retired] + [s for s in ranking if s in retired]
        return Outcome(ranking[0], "ranking", scores, ranking)
    if draw_after is not None and draw_after not in [n for n, _ in rules]:
        raise RuntimeError(f"the match allows a draw after tiebreak {draw_after!r}, which its tiebreaks do not name")
    for name, rule in rules:
        w = rule(match)
        if w is not None:
            rest = [s for s in sides if s != w]
            return Outcome(w, name, scores, [w] + rest)
        if draw_after is not None and name == draw_after:
            return Outcome(None, DRAW, scores, [], False, True)
    raise RuntimeError("a finished match must be decided by its last tiebreak (no draws)")
