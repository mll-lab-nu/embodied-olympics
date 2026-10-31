"""Our low-level throw (the reference solution of the low level, robot and mode rule 4) as the deliverable: the reference
player's whole-body throw (builtin_players.ThrowSkill, a copy of the sport's builtin_players.py beside this file;
tests check that it is the same file). Low-10: study C's whole-body underhand family with a wind-up from the game's
standing state and a recovery, one joints command per throw (the legs the player's, the reference's own gains REF_KP /
REF_KD, the legs' gravity support fed forward per row from the toolkit's robot model), searched and verified in the robot's own world (the
practice simulator's physics: the match's robot library code with the sport's ball and hands); a request picks the
table throw nearest to its release state, the azimuth's residual turns the waist.

    throw(speed, elevation_deg, azimuth_deg, release_point, *, state, spec) -> a low-level command or None
    step(*, state, spec) -> a low-level command or None      (after throw(): the legs back to the walker)
"""

import importlib.util
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("bb3_reference_players", _HERE / "builtin_players.py")
_bp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bp)

_SKILL = _bp.ThrowSkill()


def throw(speed, elevation_deg, azimuth_deg, release_point=None, *, state, spec):
    return _SKILL.throw(speed, elevation_deg, azimuth_deg, release_point, state=state, spec=spec)


def step(*, state, spec):
    return _SKILL.step(state=state, spec=spec)
