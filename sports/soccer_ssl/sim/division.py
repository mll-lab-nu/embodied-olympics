"""The two divisions of the SSL rulebook (RoboCup SSL rules 2026-09-19, ssl-rules commit 2ff4be0c, appendix
"Differences Between Divisions"; the game controller's per-division configuration, ssl-game-controller
internal/app/config/config.go and config/testdata/config.yaml: default-geometry, max-bots, free-kick-timeout,
no-progress-timeout, keeper-held-ball-timeout).

    Division A (the main configuration since soccer_ssl-2, 10-21): 11 robots per team on the 12 x 9 m field.
    Division B (preview): 5 robots per team (S9: the rulebook allows up to 6) on the 9 x 6 m field.

Every difference the rulebook lists, and nothing else (the robots, the ball, the ball speed limit, the cards, the stop
and the kick-off are the same in both divisions):
  - field 12 x 9 m (A) / 9 x 6 m (B) (§2.1.1); field margin 0.3 m along the touch lines, 0.6 m behind the goal lines
    (A) / 0.3 m on all sides (B) (§2.1.2); defense area 3.6 x 1.8 m / 2 x 1 m (§2.1.3.5); penalty mark 8 m / 6 m from
    the goal (§2.1.3.6); goal 1.8 m / 1 m wide (§2.1.4);
  - at most 11 / 6 robots per team (§3.1); a goal substitution area behind each goal line (A only, §9.1.1): robots in
    it do not count towards the limit;
  - automatic ball placement by the robots is mandatory in A, optional in B (§5.2; our B leaves it to the referee, S3);
    a failed placement in A gives a free kick to the other team (appendix A, PLACEMENT_FAILED);
  - the aimless kick rule applies in B only (§6.2.3);
  - free kick, keeper held ball and no progress time out after 5 s (A) / 10 s (B) (appendix "Overview of Timings").

`use(division)` points the field, the referee, the world, the cameras and the skill contract at one division; one
match (one process) plays one division. The plugin calls it for each match from the format's `division`
(sport.toml [formats.*] division).
"""
from __future__ import annotations

DIVISIONS = {
    "A": dict(
        name="A",
        field_length=12.0,
        field_width=9.0,
        margin_goal=0.6,          # field line -> wall behind the goal lines (§2.1.2)
        margin_touch=0.3,         # along the touch lines
        da_depth=1.8,
        da_width=3.6,
        penalty_dist=8.0,
        goal_width=1.8,
        robots=11,                # §3.1: at most 11 per team
        max_robots=11,
        free_kick_timeout_s=5.0,
        no_progress_s=5.0,
        keeper_held_s=5.0,
        aimless_kick=False,
        placement="robots",       # §5.2: mandatory automatic ball placement
        goal_substitution_area=True,
    ),
    "B": dict(
        name="B",
        field_length=9.0,
        field_width=6.0,
        margin_goal=0.3,
        margin_touch=0.3,
        da_depth=1.0,
        da_width=2.0,
        penalty_dist=6.0,
        goal_width=1.0,
        robots=5,                 # S9: 5 v 5 (the rulebook allows up to 6)
        max_robots=5,
        free_kick_timeout_s=10.0,
        no_progress_s=10.0,
        keeper_held_s=10.0,
        aimless_kick=True,
        placement="referee",      # S3: Division B may leave the placement to the referee
        goal_substitution_area=False,
    ),
}
DEFAULT = "A"
_current = {"name": None}


def get(name: str | None = None) -> dict:
    return DIVISIONS[(name or current()).upper()]


def current() -> str:
    return _current["name"] or DEFAULT


def use(name: str | None) -> dict:
    """Point every module at one division (idempotent). Returns its parameters."""
    name = (name or DEFAULT).upper()
    if name not in DIVISIONS:
        raise ValueError(f"unknown division {name!r}; one of {sorted(DIVISIONS)}")
    d = DIVISIONS[name]
    from . import camera, field, referee, world  # noqa: PLC0415

    field.configure(d)
    referee.configure(d)
    world.configure(d)
    camera.configure(d)
    _current["name"] = name
    return d
