"""The sport's own tests without pytest (the sim image has none): python diag/runtests.py [NAME ...]."""
import sys, time, traceback, importlib.util
spec = importlib.util.spec_from_file_location("t", __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "tests", "test_badminton_g1.py"))
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
names = [n for n in dir(t) if n.startswith("test_")]
want = sys.argv[1:]
for n in names:
    if want and not any(w in n for w in want):
        continue
    t0 = time.time()
    try:
        getattr(t, n)(); print("PASS", n, round(time.time() - t0, 1), flush=True)
    except Exception:
        print("FAIL", n, round(time.time() - t0, 1)); traceback.print_exc()
