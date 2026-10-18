"""The [reference] match hook of tools/check stage 5 (sport.toml [reference]): the step-4 screening loop
(tools/screen/play.py) with this directory's hooks: camera = the reference unchanged, truth = the same pilot with the
true course of each round (gates, panels, shutter phases). The match format (against the scripted pilot) uses its own
hooks (hooks_match.py: won = the match won, two heat wins); racing uses hooks.py (won = a finished round)."""
from reference_hook import hook

_racing = hook("hooks.py", camera="reference", truth="reference_truth")
_match = hook("hooks_match.py", camera="reference", truth="reference_truth")


def match(format="match", level=None, seed=1, perception="truth"):
    return (_match if format == "match" else _racing)(format, level, seed, perception)
