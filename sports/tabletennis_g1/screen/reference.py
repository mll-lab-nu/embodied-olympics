"""The [reference] match hook of tools/check stage 5 (sport.toml [reference]): the step-4 screening loop
(tools/screen/play.py, the hooks' simulated program latency DELAY = 1) with screen/hooks.py's variants: the camera-only reference
(builtin_players.OpenReference: camera images only) and its truth-perception twin (reference_truth: the ball's true
position in the frames the cameras would draw). OpenReference sends its joint targets at 50 Hz of game time whatever
the observation cadence (its live control loop's rate)."""
from reference_hook import hook

match = hook("hooks.py", camera="reference", truth="reference_truth", every=2)
