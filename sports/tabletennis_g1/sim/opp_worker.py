"""The platform opponent's planner process (sim/opponent.py _Planner): reads pickled decision snapshots on stdin,
answers each with (decision, plan ms) on stdout, in order, until stdin closes. Private (the opponent's)."""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
out = sys.stdout.buffer
sys.stdout = sys.stderr                    # nothing an import prints may reach the answer stream
import opponent  # noqa: E402

out.write(b"R")
out.flush()
while True:
    try:
        job = pickle.load(sys.stdin.buffer)
    except EOFError:
        break
    try:
        ans = (True, opponent._timed(job))
    except Exception as e:  # noqa: BLE001  (the parent re-raises it)
        ans = (False, repr(e))
    pickle.dump(ans, out)
    out.flush()
