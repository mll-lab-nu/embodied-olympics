"""tools/check stage 5, the reference check (CONTRIBUTING.md "The reference check"): the camera reference and the truth reference
of the step-4 hooks (hooks.py) through the shared hook (tools/screen/reference_hook.py, the play.py loop)."""
from reference_hook import hook

match = hook("hooks.py", camera="reference", truth="reference_truth")
