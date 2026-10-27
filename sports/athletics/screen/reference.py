"""athletics' [reference] match (docs/screening/README.md "Reference check"; tools/screen/reference_hook.py): the
Reference with camera or true perception, one meeting alone. 100 m: the high level (hooks.py, an act every 5 control
steps); 110 m hurdles: the low level (hooks_110mh.py, a plan every 2 control steps, as the service). These formats have
no scripted opponent and no levels, so tools/check stage 5 keeps their success line and does not call this hook; it
gives the step-4 truth / camera numbers (tools/screen/batch.py with the same hooks) in docs/screening/athletics.md."""
from reference_hook import hook

_high = hook("hooks.py", camera="reference", truth="reference_truth", action_level="high")
_low = hook("hooks_110mh.py", camera="reference", truth="reference_truth", action_level="low", every=2)


def match(format="100m", level=None, seed=1, perception="truth"):
    return (_low if format.startswith("110mh") else _high)(format=format, level=level, seed=seed, perception=perception)
