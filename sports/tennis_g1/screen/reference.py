"""The [reference] match hook of tools/check stage 5 (sport.toml [reference]): the step-4 screening loop
(tools/screen/play.py) with the sport's [players] reference (builtin_players.OpenReference: camera images only, the
scripted baseline; in process every act is one control cycle, so it plays every 2 control steps). A PLACEHOLDER: the
reference and the platform's side are the same scripted baseline until the trained controller exists."""
from reference_hook import hook

match = hook(every=2)
