"""tools/screen hooks of the javelin (tools/screen/README.md): the lists tools/screen/gates.py reads. The matches are played by
sports/_kit/throwing/validate.py (its configs are the variants) and written as tools/screen result files with its --screen
option, not by tools/screen/play.py (play.py plays one seat only in a format named "match"; the throws' is "solo").
Only the low level is judged: the high level is kept but not evaluated (its only decision is which throw of the
library, and a fixed program equals the reference; the internal screening notes). The gates pair every variant with one
reference, so there are two batches, each judged on its own: low (the built-in Reference: reference, baselines,
necessity, a3, a4) and skill (the reference strategy through the reference skill: a2, the release angle it asks for).
A player's own marks do not depend on the opponents' level (the scripted robots throw while the world is frozen), so
the sensitivity is measured at L1 (gates.py --levels 1).

    python3 -m kit.throwing.validate sports/javelin/plugin.py --configs ... --screen DIR --batch low|skill
    python3 tools/screen/gates.py javelin --data DIR [--levels 1]
"""
FORMAT = "solo"
ACTION_LEVEL = "low"
DELAY = 0
LEVELS = [1, 2, 3]
REFERENCE = "reference"
REPLICAS = ["replica"]                  # aims 0.01 deg off
BASELINES = ["stand_release", "arm_swing"]   # stands and lets go; swings the arm alone at its limits (no technique)
NECESSITY = ["arm_swing"]               # the tools without a skill: the boundary implementation's throw
SENSITIVITY = {"a2": ["angle:4", "angle:7"], "a3": ["waist:0.7", "waist:0.4"], "a4": ["late:3", "late:10"]}


def make_player(variant, spec, seat, seed, delay, opts):
    from kit.throwing import validate
    return validate.make_player(variant, spec, seed, "/srv/sport/plugin.py")
