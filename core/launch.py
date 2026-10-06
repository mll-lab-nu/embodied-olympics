"""Trusted launcher of a task's sim container: one metering proxy per seat (the unchanged think_proxy.py of players/
metering, copied next to core/ by the generator; seat i on port 18090 + i; model credentials stay in this container)
and the match service (core.serve)."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEATS = os.environ.get("RO_SEATS", "A,B").split(",")
DATA = os.environ.get("RCB_DATA", "/data")
PROXY = ROOT.parent / os.environ.get("RO_METER_PROXY", "players/metering/think_proxy.py")

if len(sys.argv) > 1:
    seat = sys.argv[1]
    os.environ["THINK_CLIENT_HOST"] = ("seat_" + seat.lower() if len(SEATS) > 1
                                       else os.environ.get("THINK_CLIENT_HOST", "player"))
    os.environ["THINK_USAGE_FILE"] = f"{DATA}/think_usage_{seat}.json"
    os.environ["THINK_CALLS_FILE"] = f"{DATA}/think_calls_{seat}.jsonl"
    for key in [k for k in os.environ if k.endswith("_" + seat) and k.startswith("RO_SEAT_ENV_")]:
        if os.environ[key]:                    # per-seat proxy settings: RO_SEAT_ENV_<NAME>_<SEAT> -> <NAME>
            os.environ[key[len("RO_SEAT_ENV_"):-len(seat) - 1]] = os.environ[key]
    os.execv(sys.executable, [sys.executable, str(PROXY), str(18090 + SEATS.index(seat))])

Path(DATA).mkdir(exist_ok=True)
for s in SEATS:
    open(f"{DATA}/think_calls_{s}.jsonl", "a").close()
procs = []
try:
    if PROXY.exists():
        for s in SEATS:
            procs.append(subprocess.Popen([sys.executable, __file__, s]))
    procs.append(subprocess.Popen([sys.executable, "-m", "core.serve"], cwd=ROOT.parent))
    while all(p.poll() is None for p in procs):
        time.sleep(.5)
    raise RuntimeError("a required service exited")
finally:
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()
