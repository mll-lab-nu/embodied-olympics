"""The [reference] match hook of tools/check stage 5 (sport.toml [reference]): the step-4 screening loop
(tools/screen/play.py) with the sport's [players] reference (builtin_players.TrainedReference: the L3 program on the
seat's interface, camera images only; in process every act is one control cycle, so it plays every 2 control steps),
through screen/hooks.py: the seat's camera frames as a real match delivers them (latency_steps old; tennis_g1-8:
before, the in-process seat saw the newest frame of the step itself and its serve came out weaker, see hooks.py)."""
from reference_hook import hook

match = hook("hooks.py", camera="reference", every=2)
