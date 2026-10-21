"""The [reference] match hook of tools/check stage 5 (sport.toml [reference]): the step-4 screening loop
(tools/screen/play.py) with the sport's [players] reference (builtin_players.OpenReference: camera images only; in
process every act is one control cycle, so it plays every 2 control steps: its striker's 50 Hz). The peer evidence
(the platform opponent's own player on your side, the mirror rule of 2026-10-16) is screen/levels.py."""
from reference_hook import hook

match = hook(every=2)
