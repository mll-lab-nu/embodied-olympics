"""baseball's model-free screening (tools/screen, docs/ARCHITECTURE.md §7, "step 4: model-free validation"): the variants that
tools/screen/gates.py judges. The matches are played by screen/run_matches.py (true state, no images; the variants
are documented there) and turned into gates.py's results by screen/to_results.py:

    python3 sports/baseball/screen/run_matches.py PLAYER LEVEL SEED0 SEED1 OUT
    python3 sports/baseball/screen/to_results.py DIR OUT [OUT ...]
    python3 tools/screen/gates.py baseball --data DIR
    python3 sports/baseball/screen/necessity.py DIR

Skill necessity: baseball scores without its core skills too (walks: the opponent's pitches outside the zone; nop,
which does nothing, scores runs), a value-type sport (docs/ARCHITECTURE.md §7, "skill in the loop"): no NECESSITY program; the
reference without one skill (SKILLS: never_swing, never_pitch, never_field, the same decisions otherwise) is compared
with the reference on the same seeds (screen/necessity.py)."""

FORMAT = "match"
ACTION_LEVEL = "high"
DELAY = 0                                     # the screening's simulated program latency (tools/screen/play.py); a swing: its own time
LEVELS = [1, 2, 3]                            # sport.toml [official] levels (3: the top level, scripted.Privileged)
REFERENCE = "reference"
REPLICAS = ["replica"]
BASELINES = ["nop", "fixed_swing", "random_swing"]
NECESSITY = []
SKILLS = ["never_swing", "never_pitch", "never_field"]
SENSITIVITY = {"a1": ["a1_1", "a1_2"], "a2": ["a2_1", "a2_2"], "a3": ["a3_1", "a3_2"], "a4": ["a4_1", "a4_2"],
               "b1": ["b1_1", "b1_2"], "b2": ["b2_1", "b2_2"]}
